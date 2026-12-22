// Runtime options: named settings with environment-variable overrides (docs/runtime.md "Runtime options").
#include <cstdlib>
#include <string>

#include "lokinfer/runtime/kernel.h"
#include "lokinfer/runtime/runtime.h"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace lk::rt {

std::string runtimeDeviceKey(bool gpu) {
#if TARGET_OS_IPHONE
  return gpu ? "iphone-gpu" : "iphone-cpu";
#else
  return gpu ? "mac-gpu" : "mac-cpu";
#endif
}

const std::vector<RuntimeSetting>& runtimeSettings() {
  static const std::vector<RuntimeSetting> k = {
      {"gpu.replay", "LOKINFER_GPU_REPLAY", "model",
       "0 / 1 / 2: GPU record / replay through an indirect command buffer for eligible models; 2 executes a fresh private copy of the ICB on every call (default 0)"},
      {"gpu.early_commit", "LOKINFER_GPU_EARLY_COMMIT", "model",
       "N: commit the call's first N GPU kernels at once so the GPU starts while the rest is encoded (default 2; 0 off)"},
      {"gpu.encode_qos", "LOKINFER_GPU_ENCODE_QOS", "model",
       "keep | user-interactive | user-initiated | default | utility: QoS class set on the thread that calls run "
       "(it encodes the GPU work; a low QoS can land it on an efficiency core); default keep"},
      {"gpu.commit_growth", "LOKINFER_GPU_COMMIT_GROWTH", "model",
       "g > 1: after the early commit of N kernels, commit again at segments of g*N, g^2*N, ... kernels (default "
       "4 on macOS, 0 on iOS: one early commit)"},
      {"gpu.work_budget_gflop", "LOKINFER_GPU_WORK_BUDGET_GFLOP", "model",
       "GFLOPs per command buffer before a commit (iOS default 200, macOS 0 = none)"},
      {"gpu.barrier_all", "LOKINFER_GPU_BARRIER_ALL", "process",
       "1: a barrier before every GPU dispatch (benchmarks: repeated independent calls run serialized, as a reference "
       "engine's repeated graph node; read from the environment at the first call); default 0"},
      {"gpu.inflight", "LOKINFER_GPU_INFLIGHT", "process",
       "1-4 command buffers in flight (default 2); applied to the shared GPU context when the model is created"},
      {"gpu.keep_alive_s", "LOKINFER_GPU_KEEP_ALIVE_S", "process",
       "seconds after the last GPU commit during which a heartbeat re-requests residency every 5 ms (macOS unwires an "
       "idle residency set after ~1 s; llama.cpp's fix); 0 = off (default 180)"},
      {"gpu.detach_min_mb", "LOKINFER_GPU_DETACH_MIN_MB", "process",
       "GPU allocations of at least N MB created after this model's load go into a second residency set attached to "
       "each command buffer instead of the queue's set. macOS 27 re-wires a whole queue-attached set before the next "
       "command buffer once part of it lapsed: past ~13 GB wired every submit pays it (MN5 at 256k context: TPOT 362 -> "
       "58 ms with 64). 0 = one queue set (default; model folders set it through manifest runtime_settings)"},
      {"gpu.resident_chunk_mb", "LOKINFER_GPU_RESIDENT_CHUNK_MB", "process",
       "environment only (read when the GPU context is created): host-allocated GPU buffers are committed + requested "
       "resident every N MB as they are created, so multi-GB weight loads are wired as they go instead of being packed "
       "by the memory compressor first; 0 = only at model build (default 1024)"},
      {"gpu.wait_spin_long", "LOKINFER_GPU_WAIT_SPIN_LONG", "process",
       "0 (default): a GPU wait predicted longer than gpu.wait_spin_ms (the last two waits) spins only 2 ms (the old default) "
       "before blocking instead of the whole window (no CPU heat for long calls); 1 = always spin the window"},
      {"gpu.wait_predict", "LOKINFER_GPU_WAIT_PREDICT", "process",
       "1: a GPU wait sleeps until shortly before the completion predicted from the last waits, then spins "
       "(no ~0.1-0.15 ms blocking wake-up; measured SLOWER on the M2 Max, 2026-12-01); 0 (default) = spin gpu.wait_spin_ms, then block"},
      {"gpu.wait_spin_ms", "LOKINFER_GPU_WAIT_SPIN_MS", "process",
       "milliseconds a GPU wait spins on the event before blocking (default 2). A long spin keeps the waiting CPU core "
       "busy, so the OS keeps its clock up through a call's GPU waits (a call after an idle pause otherwise runs its CPU "
       "kernels at the idle clock: iPhone Kokoro 7 -> 35 ms; prof-lokinfer idle-gap); costs a core during waits"},
      {"f16.gemm", "LOKINFER_F16_GEMM", "model",
       "f16 GEMMs (M > 1): 'tensor' (Metal 4 tensor ops) or 'steel' (default: tensor on Apple10+, else steel)"},
      {"f16.tensor_kernel", "LOKINFER_F16T_KERNEL", "model", "tensor-op GEMM flavour: nax | generic | naxr"},
      {"f16.tensor_fast", "LOKINFER_F16T_FAST", "model",
       "1: tensor-op [N, K] GEMMs with full tiles, K % 512 == 0 and no epilogue run a compile-time specialized kernel "
       "(nested K loop, half4 stores; MLX's align_M / N / K); 0 = off (default)"},
      {"f16.gemm_own", "LOKINFER_F16_GEMM_OWN", "model",
       "1: f16 [N, K] GEMMs on the default 64x64x32 / 32x32x32 tiles run lokinfer's own non-MLX kernel "
       "(f16_gemm_own.metal: 8x8-block threadgroup layout, register prefetch); 0 = steel (default)"},
      {"f16.gemm_own_plain_big_min_rows", "LOKINFER_F16_GEMM_OWN_PLAIN_BIG_MIN_ROWS", "model",
       "with f16.gemm_own = 1: plain (non-SwiGLU) GEMMs use the 64x64 tile only from this many rows (default 512)"},
      {"f16.gemm_own_swiglu1", "LOKINFER_F16_GEMM_OWN_SWIGLU1", "model",
       "with f16.gemm_own = 1: the one-loop SwiGLU GEMM (gate + up rows in one weight tile, A staged once per K step)"},
      {"f16.gemm_own_tile", "LOKINFER_F16_GEMM_OWN_TILE", "model",
       "with f16.gemm_own = 1: force that own tile (64x64 / 48x48 / 64x32 / 32x64) for GEMMs with >= f16.steel_big_min_rows rows"},
      {"f16.tensor_small_max_rows", "LOKINFER_F16T_SMALL_MAX_ROWS", "model",
       "> 0: tensor-op GEMMs (plain + SwiGLU) with at most this many rows run a one-simdgroup tile (f16.tensor_small_tile); "
       "0 (default) = off"},
      {"f16.tensor_small_min_rows", "LOKINFER_F16T_SMALL_MIN_ROWS", "model",
       "with f16.tensor_small_max_rows: the small tile runs only for GEMMs with at least this many rows "
       "(0 = no floor, default; 2026-12-07)"},
      {"f16.tensor_small_tile", "LOKINFER_F16T_SMALL_TILE", "model", "tile of f16.tensor_small_max_rows: 32x32 (default) | 32x64 | 16x64 | 32x128 (4 simdgroups of 32x32)"},
      {"f16.tensor_small_tile_m64", "LOKINFER_F16_TENSOR_SMALL_TILE_M64", "model",
       "with f16.tensor_small_max_rows: GEMMs of <= 64 rows run this one-simdgroup 64-row tile (64x32 | 64x16: all rows "
       "in one tile, every weight read once); empty = off"},
      {"f16.tensor_small_kslice", "LOKINFER_F16_TENSOR_SMALL_KSLICE", "model",
       "with f16.tensor_small_tile 32x32: K split across 2 | 4 simdgroups of one tile (sliced-K, partial sums added in "
       "threadgroup memory; transposed-B GEMMs with K % (KS * 32) == 0); 1 = off (default)"},
      {"f16.tensor_small_kslice_k64", "LOKINFER_F16_TENSOR_SMALL_KSLICE_K64", "model",
       "1: f16.tensor_small_kslice tiles also step K 64 deep (both together; 2026-12-08); 0 = off (default)"},
      {"f16.tensor_small_devb", "LOKINFER_F16_TENSOR_SMALL_DEVB", "model",
       "1: the transposed-B small tiles (32x32, 32x32 k64, 64x32) pass the weights to matmul2d as device tensor views "
       "(MPP's own load path) instead of hand-loaded fragments (2026-12-08); 0 = off (default)"},
      {"f16.tensor_small_k64", "LOKINFER_F16_TENSOR_SMALL_K64", "model",
       "1: the 32x32 small tile (transposed B) steps K 64 deep instead of 32 (twice the independent fragment loads per "
       "step: the few-row tiles are latency-bound); \"a-b\": only plain (non-SwiGLU) GEMMs with a <= rows <= b; 0 = off "
       "(default)"},
      {"f16.tensor_tile", "LOKINFER_F16T_TILE", "model", "tensor-op GEMM tile forced for every shape, e.g. 64x128"},
      {"f16.tensor_tile_swiglu", "LOKINFER_F16T_TILE_SWIGLU", "model",
       "tensor-op SwiGLU GEMM (gate|up) tile forced for every shape, e.g. 64x64 (the plain GEMMs keep the automatic tile; "
       "2026-12-01 iPhone 1B: 64x64 -4 % on gate|up at 512 rows, +15 % if forced on the down GEMM too)"},
      {"f16.attn_decode_pos_free", "LOKINFER_F16_ATTN_DECODE_POS_FREE", "model",
       "decode attention (T = 1): 1 = split count from the cache capacity and split size computed on the GPU from pos, "
       "so the encoding doesn't depend on pos (replay-safe, I4.54); 0 (default) = sized from pos on the host"},
      {"f16.attn_decode_full_gqa", "LOKINFER_F16_ATTN_DECODE_FULL_GQA", "model",
       "decode attention (T = 1): 1 (default) = one threadgroup takes the whole GQA group of a kv head (up to 4 q "
       "heads: every K / V row read once), 0 = groups of 2 or 1 (the 2026-11 kernels' choice)"},
      {"f16.attn_decode_short_keys", "LOKINFER_F16_ATTN_DECODE_SHORT_KEYS", "model",
       "decode attention (T = 1): with n <= K keys, one split (no combine on the fused path) and one q head per "
       "threadgroup (MLX sdpa_vector-like single pass on short caches); 0 = off (default)"},
      {"f16.attn_decode_un", "LOKINFER_F16_ATTN_DECODE_UN", "model",
       "decode attention (T = 1): keys per simdgroup step, 4 (default), 8 or 16 (more K / V loads in flight per step)"},
      {"f16.attn_decode_nsg", "LOKINFER_F16_ATTN_DECODE_NSG", "model",
       "decode attention (T = 1): simdgroups per threadgroup, 4 or 8 (default 8); with 4, pair it with smaller key "
       "splits (f16.attn_keys_per_split) to keep the threadgroup count up"},
      {"f16.attn_keys_per_split", "LOKINFER_F16_ATTN_KPS", "model",
       "decode attention (T = 1): keys per split, at most 32 splits; 0 = auto (ceil(n / 128) splits, at most 16; "
       "default)"},
      {"w2v.gemm", "LOKINFER_W2V_GEMM", "model",
       "wav2vec2 GEMMs (w2v_gemm / w2v_conv_gemm, f16-exact weights): force one tile for every shape, TILE[:swzS] "
       "(64x64x16_2x2, 32x64x16_2x2, 32x32x32_2x2, 16x32x32_1x2; swizzle log S); empty = the per-shape table "
       "(default)"},
      {"w2v.attn", "LOKINFER_W2V_ATTN", "model",
       "wav2vec2 flash attention (f16 Q / K / V / P, f32 accumulation and softmax): force one variant (s8_k32_t1, "
       "s4_k16_t1: s<NS> simdgroups x 8 query rows, k<BK> keys per tile, t1 = K transposed in threadgroup memory); "
       "empty = the per-shape choice (default)"},
      {"w2v.ln_simd", "LOKINFER_W2V_LN_SIMD", "model",
       "wav2vec2 LayerNorm rows: 1 (default) = one simdgroup per row (lk_w2v_ln_rows_768 / _512), 0 = the generic 256-thread "
       "row kernel"},
      {"w2v.pos_splits", "LOKINFER_W2V_POS_SPLITS", "model",
       "wav2vec2 positional conv: force the split-K count 1 / 2 / 4 (empty = 4)"},
      {"w2v.gemm_shift", "LOKINFER_W2V_GEMM_SHIFT", "model",
       "wav2vec2 GEMMs: 1 (default) = shifted last row tile (every tile full: the edge-free kernel), 0 = edge tiles"},
      {"f16.steel_small", "LOKINFER_F16_STEEL_SMALL", "model",
       "steel GEMM tile for M < 1024 rows (Mac), BMxBNxBK_WMxWN: 32x32x32_2x2 (default), 32x32x16_2x2, 32x64x16_1x2, "
       "32x64x32_2x2, 64x32x32_2x2, 64x64x16_2x2, 64x64x16_1x2, 64x64x32_2x2"},
      {"f16.tensor_splitk", "LOKINFER_F16_TENSOR_SPLITK", "model",
       "Apple10+ tensor-op GEMMs on [N, K] weights with K >= 3 max(M, N) (MLX's split-K NAX rule; Qwen's down "
       "projection): split K into this many slices (2 / 4) of float partials + a reduce; 0 = off (default; I4.57)"},
      {"f16.tensor_splitk_max_rows", "LOKINFER_F16_TENSOR_SPLITK_MAX_ROWS", "model",
       "with f16.tensor_splitk: also split K for GEMMs of at most this many rows whatever K (few-row prefill chunks "
       "expose too few tiles to hide memory latency; 2026-12-07); 0 = only the K >= 3 max(M, N) rule (default)"},
      {"f16.tensor_splitk_min_rows", "LOKINFER_F16_TENSOR_SPLITK_MIN_ROWS", "model",
       "with f16.tensor_splitk: never split K for GEMMs of fewer rows than this (they keep the automatic / small tile; "
       "2026-12-10 iPhone 1B down GEMM at 128 rows: the 32x32 small tile beats the 64x128 split-K tile); 0 = off (default)"},
      {"f16.tensor_thin", "LOKINFER_F16_TENSOR_THIN", "model",
       "a-b: Apple10+ transposed-B GEMMs (plain / residual / SwiGLU) with a <= rows <= b on lk_f16t_gemm_thin: one "
       "32x32x64 matmul2d per K chunk, weights read by MPP from device tensor views, row blocks first (MLX thin GEMM's "
       "design, own code; 2026-12-08); empty = off (default)"},
      {"f16.tensor_thin_rows", "LOKINFER_F16_TENSOR_THIN_ROWS", "model",
       "rows rule on | off: plain thin GEMMs (K <= 2048) per row count, e.g. \"rows<=88:on; rows<=98:off; *:on\""},
      {"f16.tensor_thin_rows_bigk", "LOKINFER_F16_TENSOR_THIN_ROWS_BIGK", "model",
       "rows rule on | off: plain thin GEMMs with K > 2048 (e.g. the LM down GEMM) per row count"},
      {"f16.tensor_thin_f32_ks", "LOKINFER_F16_TENSOR_THIN_F32_KS", "model",
       "K split (1 | 2 | 4 simdgroups) of the float-output thin GEMM of the split SwiGLU, one value or per rows (\"rows<=64:4; *:1\"; default f16.tensor_thin_ks)"},
      {"f16.tensor_thin_ks_n", "LOKINFER_F16_TENSOR_THIN_KS_N", "model",
       "K split (1 | 2 | 4, or off = no thin GEMM) of the plain thin GEMM per N (\"n<=2048:2; *:4\"); unset = f16.tensor_thin_ks"},
      {"f16.attn_tensor_variant_unaligned", "LOKINFER_F16_ATTN_TENSOR_VARIANT_UNALIGNED", "model",
       "tensor-op prefill attention: variant 1..7 for calls whose keys do not end on a 32-key block (unset = f16.attn_tensor_variant)"},
      {"f16.attn_tensor_sg_short", "LOKINFER_F16_ATTN_TENSOR_SG_SHORT", "model",
       "tensor-op prefill attention: \"R:N\" = calls with <= R query rows use N simdgroups (1 / 2 / 4 / 8)"},
      {"f16.attn_window_sg", "LOKINFER_F16_ATTN_WINDOW_SG", "model",
       "tensor-op window attention: max simdgroups (16 query rows each) per threadgroup, 1..16 (default 16)"},
      {"f16.attn_window_variant", "LOKINFER_F16_ATTN_WINDOW_VARIANT", "model",
       "tensor-op window attention variant bits: 16 unguarded vector loads, 8 relaxed, 32 half4 stores (16 / 24 / 48 / 56; unset = guarded)"},
      {"f16.tensor_trb", "LOKINFER_F16_TENSOR_TRB", "model",
       "1 = [K, N] (non-transposed B) NAX GEMM tiles read B as [N, K] fragments and run the transposed-B matmul2d"},
      {"f16.tensor_vb", "LOKINFER_F16_TENSOR_VB", "model",
       "1 = transposed-B NAX GEMM tiles with a volatile compiler barrier per K step (MLX gemm_nax.h's; default 0)"},
      {"f16.tensor_v4", "LOKINFER_F16_TENSOR_V4", "model",
       "1 = transposed-B NAX GEMM tiles with half4 fragment loads and a half4 full-tile epilogue (k, n % 4 == 0; default 0)"},
      {"f16.tensor_fastm", "LOKINFER_F16_TENSOR_FASTM", "model", "1: transposed-B NAX GEMMs without epilogue, N % tile == 0, K % 512 == 0 on lk_f16t_gemm_naxm (compile-time specialized like f16.tensor_fast, any M), 0 (default) = off"},
      {"f16.tensor_fastm_rows", "LOKINFER_F16_TENSOR_FASTM_ROWS", "model", "lo-hi: rows range where f16.tensor_fastm applies (default all)"},
      {"f16.tensor_fastm_tile", "LOKINFER_F16_TENSOR_FASTM_TILE", "model", "tile of the f16.tensor_fastm kernel (64x64 | 64x128 | 128x128; default the f16.tensor_tile rule)"},
      {"f16.tensor_fastm_epi", "LOKINFER_F16_TENSOR_FASTM_EPI", "model", "1 or lo-hi rows: f16.tensor_fastm also for bias / residual / GELU / clamp epilogues and [K, N] weights (compile-time twins lk_f16t_gemm_naxm_<tile>_<nt|nn>_e<bits>), 0 (default) = off"},
      {"f16.rms_gemm_epi_spec", "LOKINFER_F16_RMS_GEMM_EPI_SPEC", "model", "1: f16.rms_gemm_epi on the compile-time specialized kernel (lk_f16t_rmsgemm_nax_<tile>_s) when N % tile == 0 and K % 512 == 0, 0 (default) = off"},
      {"f16.rms_gemm_epi_tile", "LOKINFER_F16_RMS_GEMM_EPI_TILE", "model", "tile of the f16.rms_gemm_epi GEMM (64x64 | 64x128 | 128x128; default the f16.tensor_tile rule)"},
      {"f16.tensor_fastm_shift", "LOKINFER_F16_TENSOR_FASTM_SHIFT", "model", "1: the f16.tensor_fastm kernel's edge row tile moves its partial simdgroups up to rows [M - 32, M) and runs the unguarded loop (stores only its own rows), half: only when the edge row tile is >= half full (M % BM >= BM / 2), and then also below f16.tensor_fastm_rows, 0 (default) = guarded loop"},
      {"f16.embedding_vec", "LOKINFER_F16_EMBEDDING_VEC", "model", "embedding gather: halves per thread (1 / 2 / 4 / 8 / 16) and optional threads per group along the row (\"2x1024\"); 8 (default) = two half4 copies per thread in 128 x 2 groups"},
      {"f16.tensor_fastm_tile_rows", "LOKINFER_F16_TENSOR_FASTM_TILE_ROWS", "model", "per-shape tile overrides of f16.tensor_fastm_tile: \"lo-hi:TILE; ...\" (e.g. \"200-200:64x64\"), only the rows a tune measured faster"},
      {"f16.tensor_fastm_shift_rows", "LOKINFER_F16_TENSOR_FASTM_SHIFT_ROWS", "model", "row ranges \"lo-hi; lo-hi\" where f16.tensor_fastm_shift applies (empty = all rows): only the shapes a race measured faster"},
      {"f16.tensor_sk_shift_rows", "LOKINFER_F16_TENSOR_SK_SHIFT_ROWS", "model", "row ranges \"lo-hi; lo-hi\" where f16.tensor_sk_shift applies (empty = all rows)"},
      {"f16.rms_gemm_shift", "LOKINFER_F16_RMS_GEMM_SHIFT", "model", "row ranges \"lo-hi; lo-hi\" where the f16.rms_gemm_epi GEMM runs its specialized twin with the shifted edge tile (empty = off)"},
      {"f16.tensor_sk_shift", "LOKINFER_F16_TENSOR_SK_SHIFT", "model", "1: the tensor split-K GEMM's partial-row simdgroups shift up to rows [M - 32, M) and run the unguarded loop, half: only when the edge row tile holds >= half a tile (M % BM >= BM / 2), 0 (default) = guarded"},
      {"f16.tensor_fastm_vb", "LOKINFER_F16_TENSOR_FASTM_VB", "model", "1: the f16.tensor_fastm kernel (no epilogue) with MLX's per-K-step volatile compiler barrier (lk_f16t_gemm_naxm_<tile>_nt_vb), 0 (default) = without"},
      {"f16.tensor_sk_vb", "LOKINFER_F16_TENSOR_SK_VB", "model", "1: the tensor split-K GEMM (1D grid, BK 512) with MLX's per-K-step volatile compiler barrier, 0 (default) = without"},
      {"f16.tensor_sk_spec", "LOKINFER_F16_TENSOR_SK_SPEC", "model", "1 (or shift: only when f16.tensor_sk_shift shifted the edge tile): the tensor split-K GEMM (1D grid, B transposed) on its nested-loop specialized twin when each partition's K % 512 == 0, 0 (default) = general loop"},
      {"f16.tensor_v4_k64", "LOKINFER_F16_TENSOR_V4_K64", "model", "1: the f16.tensor_v4 tiles with 64-deep K steps (KK 4), 0 (default) = 32-deep"},
      {"f16.rms_gemm_epi", "LOKINFER_F16_RMS_GEMM_EPI", "model",
       "rmsnorm + [N, K] GEMM (non-SwiGLU) for <lo>-<hi> rows: per-row rstd + a tensor GEMM scaling A by gamma on load and output rows by rstd (no normalized workspace; FlashNorm), default off"},
      {"f16.tensor_splitk_grid1d", "LOKINFER_F16_TENSOR_SPLITK_GRID1D", "model",
       "1 = transposed-B split-K NAX on MLX's 1D partition-major grid with float4 partial stores"},
      {"f16.tensor_splitk_bk", "LOKINFER_F16_TENSOR_SPLITK_BK", "model",
       "256 = transposed-B split-K NAX tiles with a 256-deep K step (MLX's split-K NAX; default 512)"},
      {"f16.tensor_v4_max_k", "LOKINFER_F16_TENSOR_V4_MAX_K", "model",
       "f16.tensor_v4 only for K <= this (0 = any K; iPhone 2026-12-11: K 3072 down projection ran 1-3 % slower on v4)"},
      {"f16.tensor_mpp", "LOKINFER_F16_TENSOR_MPP", "model",
       "rows \"a-b\": transposed-B GEMMs on lk_f16t_gemm_mpp (one matmul2d per threadgroup, A / B device views; over f16.tensor_thin)"},
      {"f16.tensor_mpp_tile", "LOKINFER_F16_TENSOR_MPP_TILE", "model",
       "f16.tensor_mpp op tile OMxON: 32x32 | 64x32 | 32x64 (sg 1), 64x64 (sg 2 | 4), 128x64 | 64x128 | 128x128 (sg 4); default 64x64"},
      {"f16.tensor_mpp_bk", "LOKINFER_F16_TENSOR_MPP_BK", "model", "f16.tensor_mpp K per op run: 64 (default) | 128 | 32 (built pairs only)"},
      {"f16.tensor_mpp_sg", "LOKINFER_F16_TENSOR_MPP_SG", "model", "f16.tensor_mpp simdgroups per op: 1 | 2 | 4 (default 4)"},
      {"f16.tensor_thin_bk", "LOKINFER_F16_TENSOR_THIN_BK", "model",
       "f16.tensor_thin: K per matmul2d chunk, 64 (default) | 128 (ks 1 | 2 only)"},
      {"f16.tensor_thin_rb", "LOKINFER_F16_TENSOR_THIN_RB", "model",
       "f16.tensor_thin: 32-row blocks per threadgroup, 1 (default) | 2 (both blocks of a 64-row band read each weight "
       "chunk together; ks 1 | 2 only)"},
      {"f16.tensor_thin_ks", "LOKINFER_F16_TENSOR_THIN_KS", "model", "f16.tensor_thin: simdgroups splitting K, 1 | 2 | 4 (default 4)"},
      {"f16.tensor_thin_sw_ks", "LOKINFER_F16_TENSOR_THIN_SW_KS", "model",
       "f16.tensor_thin SwiGLU (gate|up) GEMMs: simdgroups splitting K, 1 | 2 | 4 (default f16.tensor_thin_ks)"},
      {"f16.tensor_bk", "LOKINFER_F16_TENSOR_BK", "model",
       "NAX tensor-op GEMM tiles' K step: 512 (default) | 256 (the *_bk256 twins; MLX's small-device NAX tiles, 2026-12-10)"},
      {"f16.tensor_thin_shift", "LOKINFER_F16_TENSOR_THIN_SHIFT", "model",
       "1: f16.tensor_thin's last row block is shifted back to a full 32-row tile ending at row M (rows 16-47 at M = 48; "
       "stores only its new rows), so no block takes the edge path; 0 = off (default; 2026-12-10)"},
      {"f16.tensor_swizzle_few", "LOKINFER_F16_TENSOR_SWIZZLE_FEW", "model",
       "1: tensor-op GEMMs with 2-3 row blocks order the grid row blocks first (the blocks sharing a weight column block "
       "run together: weights streamed once, MLX thin GEMM's order; 2026-12-08); 0 = column blocks first (default)"},
      {"f16.tensor_swizzle", "LOKINFER_F16_TENSOR_SWIZZLE", "model",
       "Apple10+ tensor-op GEMMs: swizzle_log (tile order: 2^s row blocks per column sweep) once the grid has > 3 row "
       "blocks; -1 = 1 (default, MLX's generic rule; MLX uses 2 on its 's' / 'c' device classes)"},
      {"f16.steel_big_min_rows", "LOKINFER_F16_STEEL_BIG_MIN_ROWS", "model",
       "steel f16 GEMMs: the big tile (f16.steel_big) only from this many rows (default 1024 macOS, 0 iOS; I4.56)"},
      {"f16.steel_big_min_n", "LOKINFER_F16_STEEL_BIG_MIN_N", "model",
       "steel f16 GEMMs: the big tile only for N >= this many columns as well (default 0)"},
      {"gpu.native_apple_kernels", "LOKINFER_GPU_NATIVE_APPLE_KERNELS", "model",
       "1 = allow Apple-library GPU kernels (MPS) where a per-op setting asks for them (f16.mps_gemm_min_rows); 0 = "
       "lokinfer's own kernels only (default). Policy: only for ops where we tried and failed to beat Apple's kernel"},
      {"f16.mps_gemm_min_rows", "LOKINFER_F16_MPS_GEMM_MIN_ROWS", "model",
       "f16 GEMMs on [N, K] weights (no epilogue or a residual add) with at least this many rows run on MPS's "
       "MPSNDArrayMatrixMultiplication instead of our kernel (needs gpu.native_apple_kernels = 1); 0 = off (default; I4.60d)"},
      {"f16.mps_gemm_epi", "LOKINFER_F16_MPS_GEMM_EPI", "model",
       "1 = the f16.mps_gemm_min_rows MPS path also for [N, K] GEMMs with a bias + residual (+ clamp) epilogue, 2 = "
       "for every bias (+ clamp / GELU) GEMM: MPS (res + x w^T), then lokinfer's bias + activation pass in place "
       "(N % 4 == 0); 0 = off (default)"},
      {"f16.mps_gemm_epi_min_k", "LOKINFER_F16_MPS_GEMM_EPI_MIN_K", "model",
       "with f16.mps_gemm_epi: only GEMMs with K >= this (0 = any K, default)"},
      {"f16.gemm_db", "LOKINFER_F16_GEMM_DB", "model",
       "1: aligned 64x64 big-tile f16 GEMMs (B transposed) run the double-buffered K loop (lk_f16o_gemm_64x64_nt_db); 0 (default) = off"},
      {"f16.steel_mid", "LOKINFER_F16_STEEL_MID", "model", "tile for f16.steel_mid_max_rows (same values as f16.steel_small; default 64x32x32_2x2)"},
      {"f16.steel_mid_max_rows", "LOKINFER_F16_STEEL_MID_MAX_ROWS", "model",
       "> 0: plain steel GEMMs that would take the big tile with m < this and n <= f16.steel_mid_max_n run f16.steel_mid; "
       "0 (default) = off"},
      {"f16.steel_mid_max_n", "LOKINFER_F16_STEEL_MID_MAX_N", "model", "column limit of f16.steel_mid_max_rows (default 4096)"},
      {"f16.steel_big", "LOKINFER_F16_STEEL_BIG", "model", "steel GEMM tile for big grids (same values; default 64x64x32_2x2)"},
      {"f16.cnn_batch", "LOKINFER_F16_CNN_BATCH", "model", "audio_cnn chunks per batch (default 8 macOS, 4 iOS)"},
      {"f16.attn_gqa_pair", "LOKINFER_F16_ATTN_GQA_PAIR", "model",
       "prefill attention (T > 1): 1 = both q heads of a kv head per threadgroup (K / V tiles staged once), 0 (default)"},
      {"f16.rms_ss", "LOKINFER_F16_RMS_SS", "model",
       "decode (M = 1): the *_w12_ss ops' rmsnorm sum of squares from the producing GEMV (no rmsnorm dispatch): "
       "1 = a total by the producer's last threadgroup, 2 = per-threadgroup partials summed by the consumer, "
       "0 (default) = off (separate rmsnorm)"},
      {"f16.w12_tile_small", "LOKINFER_F16_W12_TILE_SMALL", "model",
       "direct w12 GEMM below f16.w12_big_min_rows: 32x32 (default) or 64x32 (rows x columns) tiles"},
      {"f16.w12_corr_after", "LOKINFER_F16_W12_CORR_AFTER", "model",
       "direct w12 GEMM (M > 1): 1 = the w12 corrections added after the K loop (the B loader only unpacks), 0 (default) = "
       "patched into the B tiles"},
      {"gemm.legacy", "LOKINFER_GEMMB_LEGACY", "model", "generic f32 GEMM (gemm_bias[_relu]_f32): 1 = the 2026-11-01 dispatch rules"},
      {"gemm.target_tgs", "LOKINFER_GEMMB_TGS", "model",
       "generic f32 GEMM: split K until the grid has about this many threadgroups (default 64 macOS, 32 iOS)"},
      {"gemm.sk_max_m", "LOKINFER_GEMMB_SKMAX", "model", "generic f32 GEMM: split-K steel tiles up to this M (default 256)"},
      {"gemm.mid_cfg", "LOKINFER_GEMMB_MID", "model",
       "generic f32 GEMM, M <= sk_max_m: split-K tile index 0..7 (32x32x16, 64x64x16, 64x32x16, 64x32x32, 32x64x16, "
       "32x32x32, 16x32x16, 16x64x16; default 0), -1 lk_gemm, -3 / -5 the BK 16 / 32 tiled kernel"},
      {"gemm.big_cfg", "LOKINFER_GEMMB_BIG", "model",
       "generic f32 GEMM, M > sk_max_m: the same choices (default -1 lk_gemm macOS, -5 iOS)"},
      {"gemm.min_kc", "LOKINFER_GEMMB_MINKC", "model", "generic f32 GEMM: at least this much K per split (default 64, min 16)"},
      {"gemm.small_max_m", "LOKINFER_GEMMB_SMALLM", "model", "generic f32 GEMM: the split-K small-M kernel up to this M (default 8)"},
      {"f16.cpu_gemm", "LOKINFER_F16_CPU_GEMM", "model",
       "CPU f16 GEMMs (M >= 16): sme (default: our SME2 kernel where available, else Accelerate on the Mac), amx = "
       "Accelerate (BNNS f16, else f16 -> f32 + cblas_sgemm), sgemm = f16 -> f32 + cblas_sgemm only, or a rule of them "
       "on rows (e.g. rows<=120:sme; *:sgemm)"},
      {"f16.steel_splitk", "LOKINFER_F16_STEEL_SPLITK", "model",
       "steel f16 GEMMs (transposed B, residual or no epilogue): split K into 2 / 4 slices when the 32x32 grid has "
       "fewer threadgroups than this target and K >= max(M, N); 0 (default) = off"},
      {"f16.ln_gemm_fused", "LOKINFER_F16_LN_GEMM_FUSED", "model",
       "layernorm_gemm_bias[_gelu]_opt: 1 = LayerNorm applied in the GEMM's A load (lk_f16o_gemm_ln, one dispatch) when the "
       "GEMM runs a plain steel tile; 0 (default) = the standalone LayerNorm + the GEMM (the fused kernel lost at every "
       "Qwen3-ASR encoder row, 2026-12-09)"},
      {"f16.layernorm_1pass", "LOKINFER_F16_LAYERNORM_1PASS", "model",
       "1 (default): layernorm_f16_gpu's row-in-registers kernel with one threadgroup reduction (shifted sum + sum of "
       "squares) and gamma / beta loaded up front (2 barriers instead of 4; chained vs MLX at 26 / 104 / 383 / 1455 rows "
       "1.615 / 1.492 / 1.085 / 0.566 vs 1.906 / 1.660 / 1.328 / 0.417, same accuracy); 0 = the two-pass kernel (2026-12-09)"},
      {"f16.steel_splitk_epi", "LOKINFER_F16_STEEL_SPLITK_EPI", "model",
       "with f16.steel_splitk: split K also for non-transposed B and for bias / GELU / clamp epilogues (applied in the "
       "reduce); 0 (default) = off (2026-12-07)"},
      {"f16.attn_prefill_nsg", "LOKINFER_F16_ATTN_PREFILL_NSG", "model",
       "prefill attention (T > 1, lko_flash path): simdgroups per threadgroup (8 query rows each: 1 / 2 / 4 / 8), or a "
       "tune rule on rows (\"rows<=64:1; *:4\"); default 4"},
      {"f16.attn_decode_ne4", "LOKINFER_F16_ATTN_DECODE_NE4", "model",
       "decode attention (T = 1, head dim 128): 1 = lk_f16o_attn_decode_ne4 (4 keys per simdgroup step, 8 lanes per "
       "key, 3-level reductions), 0 = one key per simdgroup step (default)"},
      {"wino.mm_bd", "LOKINFER_WINO_MM_BD", "model",
       "1-D Winograd GEMMs (lk_wino_mm_lc, 32-tile threadgroups): 1 = read the transformed weights U straight from "
       "device memory instead of staging them in threadgroup memory (bit-identical); 2 = the transformed input too (no "
       "threadgroup memory; default on macOS); 0 = staged (default on iOS)"},
      {"f16.attn_decode_tr", "LOKINFER_F16_ATTN_DECODE_TR", "model",
       "decode attention (T = 1; attention_gqa_opt / attention_rope_kv_opt): the transpose-reduce kernels "
       "(lk_f16o_attn_decode_tr / _rkv_tr: 8 keys per simdgroup step, shuffle transpose-reduce instead of one simd_sum "
       "per key and head, one exp2 per lane) from N keys (pos + 1) on; 1 = always, 0 = off (default)"},
      {"f16.steel_swizzle_mb", "LOKINFER_F16_STEEL_SWIZZLE_MB", "model",
       "steel GEMMs (plain + fused SwiGLU) whose weight matrix is at least this many MB walk M tiles fastest "
       "(swizzle_log = ceil(log2(M tiles))): the threadgroups sharing a weight tile run together and the weights stream "
       "from DRAM about once (weights larger than the system cache; 2026-11-29 research gemm_mid_m); 0 = off (default)"},
      {"f16.steel_shift_m", "LOKINFER_F16_STEEL_SHIFT_M", "model",
       "steel f16 GEMMs (lk_f16o_gemm): 1 = the partial last M tile is moved up to end at row M and runs the aligned "
       "loop (recomputes the overlap, stores only its rows), 0 = bounds-checked loads (default)"},
      {"f16.lm_head_rmsf", "LOKINFER_F16_LM_HEAD_RMSF", "model",
       "1: the final RMSNorm folded into the dense LM head's single dispatch (lk_f16o_lm_head_ks_rmsf); 0 = off (default; "
       "2026-12-10: every threadgroup re-reduces the row, 0.98-1.30 vs the two-dispatch 0.895 at decode)"},
      {"f16.lm_head_ks", "LOKINFER_F16_LM_HEAD_KS", "model",
       "f16 LM head (lm_head_last_opt): <NSG>x<NR> = the K-split kernel (lk_f16o_lm_head_ks: 8x1, 4x1, 4x2, 8x2, 4x4), "
       "0 / unset = lk_f16o_lm_head (default)"},
      {"f16.attn_pad_keys", "LOKINFER_F16_ATTN_PAD_KEYS", "model",
       "1 = attention_qkv_opt prefill chunks zero the K / V cache rows from pos + T to the next 32-key boundary (when the "
       "cache holds them) so the tensor attention runs its aligned twin; 0 = off (default)"},
      {"f16.attn_fuse_qkr", "LOKINFER_F16_ATTN_FUSE_QKR", "model",
       "attention_qkv_opt at T = 1 (head dim 128): 1 = QK-norm + RoPE + KV write in the decode attention prologue "
       "(default), 0 = the separate qknorm_rope_kv kernel"},
      {"f16.q8_gemv", "LOKINFER_F16_Q8_GEMV", "model",
       "8-bit and 4-bit (MLX affine; *_q4_opt shares every f16.q8_* setting) decode GEMVs: lk_q8_gemv_ks shape <SG>x<R> (simdgroups splitting K x rows per "
       "threadgroup): 8x1 (default), 4x1, 4x2, 8x2, 2x4, 4x4"},
      {"f16.q4_gemv", "LOKINFER_F16_Q4_GEMV", "model",
       "4-bit decode GEMVs (*_q4_opt, the SwiGLU one: f16.q4_gemv_swiglu): lk_q4_gemv_ks shape <SG>x<R>[v32]: 4x4 "
       "(default), 8x1, 4x1, 4x2, 8x2, 2x4, 8x4, 4x8, 2x8, 3x4; v32 (4x4, 4x2, 2x4, 8x2, 3x4) = 32 values per lane per "
       "step (the other f16.q8_* settings apply to both widths)"},
      {"f16.q4_gemv_swiglu", "LOKINFER_F16_Q4_GEMV_SWIGLU", "model",
       "4-bit gate|up SwiGLU decode GEMV (rmsnorm_gemm_swiglu_q4_opt at M = 1): its own lk_q4_gemv_ks shape <SG>x<R>[v32] "
       "(default 4x4; v32 = 32 values per lane per step)"},
      {"f16.q4_half_dequant", "LOKINFER_F16_Q4_HALF_DEQUANT", "model",
       "4-bit M > 1 loaders (few-row, steel, Apple10+ tensor): 1 = nibbles -> half exactly ((v | 0x6400) - 1024) + a half "
       "fma (default; bit-identical weights), 0 = float fma"},
      {"f16.q4_rms_gemv_fused", "LOKINFER_F16_Q4_RMS_GEMV_FUSED", "model",
       "4-bit rmsnorm + GEMV ops at M = 1: 1 = the rmsnorm folded into the GEMV (lk_q4_rmsi_gemv_ks) for both ops, 2 = "
       "only rmsnorm_gemm_q4_opt (qkv), 0 = a separate rmsnorm dispatch (default)"},
      {"f16.q8_direct_max_rows", "LOKINFER_F16_Q8_DIRECT_MAX_ROWS", "model",
       "8-bit GEMMs with 1 < M <= this: lk_q8_gemm (steel with a B loader dequantizing int8 tiles, MLX qmm_t's design); "
       "above: dequant_q8 into an f16 scratch + the f16 GEMM (default 1024)"},
      {"f16.q8_few_max_rows", "LOKINFER_F16_Q8_FEW_MAX_ROWS", "model",
       "8-bit GEMMs with 2 <= M <= this (max 16, default 16): lk_q8_gemm_fr (llama.cpp mul_mv_mma's few-row 8x8 MMA, "
       "int8 weights straight into registers); 0 / 1 = off"},
      {"f16.q8_big_min_rows", "LOKINFER_F16_Q8_BIG_MIN_ROWS", "model",
       "8-bit direct GEMM: 64x64 tiles from this many rows (default 64), below the small tile"},
      {"f16.q8_tile_small", "LOKINFER_F16_Q8_TILE_SMALL", "model",
       "8-bit direct GEMM small tile: 32x32 (default), 64x32, or 64x32@N (64x32 only for N >= N, e.g. MN5: 64x32@512)"},
      {"f16.q8_half_dequant", "LOKINFER_F16_Q8_HALF_DEQUANT", "model",
       "8-bit direct GEMM B loader: 1 = bytes -> half exactly ((q | 0x6400) - 1024, MLX / llama.cpp) + a half fma "
       "(single rounding: the same weights), 0 = float fma + one rounding to half"},
      {"f16.q8_tensor_max_rows", "LOKINFER_F16_Q8_TENSOR_MAX_ROWS", "model",
       "Apple10+ GPUs: 8-bit GEMMs with few-row max < M <= this run lk_f16t_gemm[_swiglu]_q8_nax (tensor ops, int8 B "
       "fragments dequantized as they load); default 1024; 16 = off"},
      {"f16.q8_tensor_shared_min_rows", "LOKINFER_F16_Q8_TENSOR_SHARED_MIN_ROWS", "model",
       "Apple10+ 8-bit tensor-op GEMMs from this many rows (N % 128 == 0): lk_f16t_gemm[_swiglu]_q8s_nax (128 x 128, "
       "the dequantized B tile shared in threadgroup memory: one dequant per 128 rows); default off"},
      {"f16.q8_rms_gemv_fused", "LOKINFER_F16_Q8_RMS_GEMV_FUSED", "model",
       "8-bit rmsnorm + GEMV ops at M = 1: 1 = the rmsnorm folded into the K-split GEMV's single pass "
       "(lk_q8_rmsi_gemv_ks: no normalized-row rounding, no separate dispatch), 2 = the same for rmsnorm_gemm_q8 only "
       "(qkv), 0 = rmsnorm dispatch + GEMV (default)"},
      {"f16.q8_splitk", "LOKINFER_F16_Q8_SPLITK", "model",
       "8-bit direct GEMMs without SwiGLU (q / kv / o / down): split K into S <= 8 slices (float partials + one reduce) "
       "when the tile grid has fewer threadgroups than this target (MLX qmm_splitk: ~512); 0 = off (default)"},
      {"q38.rmsnorm", "LOKINFER_Q38_RMSNORM", "model",
       "Qwen3.8 rmsnorm_q38: opt (default) = x in registers, half4 loads (layer widths: W / (4 q38.rmsnorm_v) threads "
       "per row; 256-wide head groups: one simdgroup each); basic = one threadgroup per group, scalar loads"},
      {"q38.rmsnorm_v", "LOKINFER_Q38_RMSNORM_V", "model", "q38.rmsnorm opt: half4 per thread for layer widths: 1, 2, 4 (default)"},
      {"q38.sigmoid_mul_v", "LOKINFER_Q38_SIGMOID_MUL_V", "model",
       "Qwen3.8 sigmoid_mul (attention output gate): halves per thread from 2^20 elements, 1 (default), 4 or 8 (half4 loads; same math)"},
      {"f16.kv_write_v", "LOKINFER_F16_KV_WRITE_V", "model",
       "kv_write_f16_gpu: halves per thread from T * D >= 32768, 1 (default) or 8 (one 16-byte copy; D % 8 == 0, aligned buffers)"},
      {"f16.qk_emb_v", "LOKINFER_F16_QK_EMB_V", "model",
       "embedding_q4k_opt: values per thread, 1 (default) or 8 (one 32-bit nibble load, one scale decode; same math)"},
      {"f16.q8_splitk_smax", "LOKINFER_F16_Q8_SPLITK_SMAX", "model",
       "f16.q8_splitk: most K slices S (default 8; each slice keeps K / S % 64 == 0)"},
      {"f16.q8_t64x32", "LOKINFER_F16_Q8_T64X32", "model",
       "8-bit direct GEMM: \"MxNxK,...\" exact aligned shapes run unsplit 64x32 tiles (needs f16.q8_tile_small 64x32; default none)"},
      {"f16.q80_pt", "LOKINFER_F16_Q80_PT", "model",
       "Q8_0: 1 = aligned plain 64x64 direct tiles prefetch the next K step + k-major weight staging, 2 = + 32-bit offsets (67 GPRs: 6 tiles per core) (default 0)"},
      {"f16.q80_pt32", "LOKINFER_F16_Q80_PT32", "model",
       "Q8_0: 1 = the aligned 64x32 direct tiles (f16.q8_tile_small / f16.q8_t64x32) prefetch the next K step + k-major staging on 32-bit offsets (default 0)"},
      {"f16.q80_hy", "LOKINFER_F16_Q80_HY", "model",
       "Q8_0: \"MxNxK:F:S,...\" exact aligned shapes run F whole-K 64-row tile rows + the rest in S K slices (needs f16.q8_splitk)"},
      {"f16.q80_hy2", "LOKINFER_F16_Q80_HY2", "model",
       "with f16.q80_hy: 1 = the whole-K and split tail tiles as two barrier-free dispatches (fewer registers each; default 0)"},
      {"f16.q80_sk_serial", "LOKINFER_F16_Q80_SK_SERIAL", "model",
       "with f16.q80_sk_pf 2 / 3: \"MxNxK:S,...\" exact aligned Q8_0 shapes split K in S slices only when the call follows a barrier (runs alone); beside independent work they run direct tiles"},
      {"f16.q80_sk_s", "LOKINFER_F16_Q80_SK_S", "model",
       "with f16.q80_sk_pf 2: \"MxNxK:S,...\" K slices for exact aligned Q8_0 shapes (1 = no split; uneven slices allowed)"},
      {"f16.q80_sk_pf", "LOKINFER_F16_Q80_SK_PF", "model",
       "with f16.q8_splitk, Q8_0: 1 = full 64x64 split-K tiles prefetch the next K step into registers, 2 = + k-major weight staging, 3 = + 32-bit offsets (default 0)"},
      {"f16.q8_splitk_min_k", "LOKINFER_F16_Q8_SPLITK_MIN_K", "model",
       "with f16.q8_splitk: only GEMMs with K >= this split K (default 0 = any K)"},
      {"f16.q40_big2_rows", "LOKINFER_F16_Q40_BIG2_ROWS", "model",
       "\"lo,hi[,MINN]\": Q4_0 GEMMs with lo..hi rows and N >= MINN take the 128x64 tile (4x2 simdgroups) (default 0 = off)"},
      {"f16.q8_splitk_max_rows", "LOKINFER_F16_Q8_SPLITK_MAX_ROWS", "model",
       "with f16.q8_splitk: only GEMMs with M <= this split K (default 0 = any M)"},
      {"f16.q8_splitk_max_tiles", "LOKINFER_F16_Q8_SPLITK_MAX_TILES", "model",
       "with f16.q8_splitk: only GEMMs whose tile grid has <= this many tiles split K (default 0 = any)"},
      {"f16.q8_splitk_small_n", "LOKINFER_F16_Q8_SPLITK_SMALL_N", "model",
       "f16.q8_splitk: N <= this splits on 32x32 tiles at any row count (small-N projections; default 0 = off)"},
      {"f16.q4_tensor_tile", "LOKINFER_F16_Q4_TENSOR_TILE", "model",
       "Apple10+ 4-bit plain tensor-op GEMMs: 64x128 (default when N % 128 == 0) or 64x64 (more threadgroups)"},
      {"f16.q8_tensor_tile", "LOKINFER_F16_Q8_TENSOR_TILE", "model", "f16.q4_tensor_tile for the 8-bit ops"},
      {"f16.q4_tensor_small_rows", "LOKINFER_F16_Q4_TENSOR_SMALL_ROWS", "model",
       "Apple10+ 4-bit GEMMs with 2 .. this many rows on 16-row tensor-op tiles (lk_f16t_gemm_q4_nax_16x64, "
       "lk_f16t_gemm_gu_q4_nax_16) instead of the few-row kernel; 0 = off (default)"},
      {"f16.q4_staged_max_rows", "LOKINFER_F16_Q4_STAGED_MAX_ROWS", "model",
       "Apple10+ 4-bit GEMMs with 2 .. this many rows on the staged kernels (lk_f16t_gemm[_gu]_q4st_nax_m16 / _m64: "
       "MLX's QuantizedBlockLoaderStaged structure, contiguous 16-byte weight fetches); 0 = off (default)"},
      {"f16.q4_gemv_nax_rows", "LOKINFER_F16_Q4_GEMV_NAX_ROWS", "model",
       "Apple10+ 4-bit GEMMs with 2 .. this many rows (<= 16) on lk_f16t_gemv[_gu]_q4_nax (MLX qmv_nax-style: k-permuted "
       "fragments, 16-byte weight loads per lane, 8 simdgroups over K); 0 = off (default)"},
      {"f16.q4_staged_min_rows", "LOKINFER_F16_Q4_STAGED_MIN_ROWS", "model",
       "f16.q4_staged_max_rows' lower bound (default 2)"},
      {"f16.q4_staged_m16_max_rows", "LOKINFER_F16_Q4_STAGED_M16_MAX_ROWS", "model",
       "staged 4-bit kernels: up to this many rows the 2-simdgroup 16-row kernel, above the 4-simdgroup 64-row one "
       "(default 16; 0 = always 64-row, MLX's choice)"},
      {"f16.q4_tensor_small_bn", "LOKINFER_F16_Q4_TENSOR_SMALL_BN", "model",
       "f16.q4_tensor_small_rows tiles: 64 (default) or 32 output columns (twice the threadgroups)"},
      {"f16.q4_swiglu_gu", "LOKINFER_F16_Q4_SWIGLU_GU", "model",
       "f16.q8_swiglu_gu for the 4-bit ops (lk_f16t_gemm_gu_q4_nax[_hd]); 0 = off (default; iPhone Llama 3B 4-bit: 1024)"},
      // Q8_0 (the GGUF ports, *_q80_opt ops: the q8 kernels with BITS 80); every other f16.q8_* setting applies too
      {"f16.q80_gemv", "LOKINFER_F16_Q80_GEMV", "model", "Q8_0 decode GEMV shape <SG>x<R> (as f16.q8_gemv; default 8x1)"},
      {"f16.q8_gemv_short", "LOKINFER_F16_Q8_GEMV_SHORT", "model",
       "8-bit-family plain decode GEMVs with K <= MAXK on another shape: \"<SG>x<R>:<MAXK>\" (short-K projections; default off)"},
      {"f16.q8_gemv_long", "LOKINFER_F16_Q8_GEMV_LONG", "model",
       "8-bit-family plain decode GEMVs with K >= MINK on another shape: \"<SG>x<R>:<MINK>\" (default off)"},
      {"f16.q8_gemv_small", "LOKINFER_F16_Q8_GEMV_SMALL", "model",
       "8-bit-family decode GEMVs (q8 / q80 / k-quants ...) with N <= MAXN on another shape: \"<SG>x<R>:<MAXN>\" "
       "(small-N projections; default off)"},
      {"f16.q80_half_dequant", "LOKINFER_F16_Q80_HALF_DEQUANT", "model",
       "1: Q8_0 bytes -> half exactly ((q ^ 0x80) | 0x6400 - 1152) + a half multiply in the steel / tensor loaders "
       "(bit-identical weights); 0 = float (default)"},
      {"f16.q8_overlap", "LOKINFER_F16_Q8_OVERLAP", "model",
       "1: q8-family GEMMs (q8 / q4 / q40 / q80 / k-quants) that take a direct path without a K split declare their "
       "f16 scratch idle, so independent GEMMs run without a barrier between them; 0 = only M = 1 (default)"},
      {"f16.q8_splitk_direct", "LOKINFER_F16_Q8_SPLITK_DIRECT", "model",
       "\"MAXN:MINROWS\": q8-family GEMMs with N <= MAXN and M >= MINROWS never split K (f16.q8_splitk); 0 = off (default)"},
      {"f16.q80_swiglu_gu", "LOKINFER_F16_Q80_SWIGLU_GU", "model",
       "f16.q8_swiglu_gu for the Q8_0 ops (lk_f16t_gemm_gu_q80_nax[_hd]); 0 = off (default)"},
      {"f16.q80_tensor_tile", "LOKINFER_F16_Q80_TENSOR_TILE", "model",
       "f16.q8_tensor_tile for the Q8_0 ops: 64x128 (default) or 64x64"},
      {"f16.q80_tensor_small_rows", "LOKINFER_F16_Q80_TENSOR_SMALL_ROWS", "model",
       "Apple10+: Q8_0 GEMMs of 2 .. this many rows on 16-row tensor tiles (lk_f16t_gemm[_gu]_q80_nax_16*); 0 = off (default)"},
      // Q4_K / Q6_K (the GGUF Q4_K_M port, *_q4k_opt / *_q6k_opt: the q8 kernels with BITS 41 / 61)
      {"f16.qk_head_gemv", "LOKINFER_F16_QK_HEAD_GEMV", "model",
       "Q4_K / Q6_K LM head GEMV shape <SG>x<R>[s] (lm_head_last_q4k / q6k; default 4x4; q6k also 3x4, 6x2, 3x2, 2x4, 8x2; s = the subnormal decode: q6k 4x4s 8x2s 4x2s 8x1s 2x4s, q4k 4x4s)"},
      // MX (bits 88 / 84, the MX ports G / H)
      {"f16.mx8_gemv", "LOKINFER_F16_MX8_GEMV", "model", "mxfp8 decode GEMV shape <SG>x<R> (lk_mx8_gemv_ks; default 4x4; 8x1 4x1 4x2 8x2 2x4 3x4)"},
      {"f16.mx4_gemv", "LOKINFER_F16_MX4_GEMV", "model", "mxfp4 decode GEMV shape <SG>x<R>[v32] (lk_mx4_gemv_ks; default 4x4)"},
      {"f16.mx_gemv_nax_rows", "LOKINFER_F16_MX_GEMV_NAX_ROWS", "model", "MX few-row tensor GEMV for 2 .. this many rows (<= 16; Apple10; default 0)"},
      {"f16.mx_gemv_nax_vl", "LOKINFER_F16_MX_GEMV_NAX_VL", "model", "values per lane and step of the MX few-row tensor GEMV: 16 (default) or 32"},
      {"f16.mx8_gemv_nax_vl", "LOKINFER_F16_MX8_GEMV_NAX_VL", "model", "f16.mx_gemv_nax_vl for mxfp8 only (overrides the shared key)"},
      {"f16.mx4_gemv_nax_vl", "LOKINFER_F16_MX4_GEMV_NAX_VL", "model", "f16.mx_gemv_nax_vl for mxfp4 only (overrides the shared key)"},
      {"f16.mx_rms_gemv_fused", "LOKINFER_F16_MX_RMS_GEMV_FUSED", "model", "MX decode GEMV with the rmsnorm folded: 1 = both rms ops, 2 = qkv only, 0 = off (default)"},
      {"f16.mx_staged_max_rows", "LOKINFER_F16_MX_STAGED_MAX_ROWS", "model", "MX staged tensor GEMM up to this many rows (Apple10; 0 = off, default)"},
      {"f16.mx_staged_min_rows", "LOKINFER_F16_MX_STAGED_MIN_ROWS", "model", "MX staged tensor GEMM from this many rows (default 2)"},
      {"f16.mx_staged_m16_max_rows", "LOKINFER_F16_MX_STAGED_M16_MAX_ROWS", "model", "MX staged: 16-row tiles up to this many rows, 64-row above (default 16)"},
      {"f16.mx_swiglu_gu", "LOKINFER_F16_MX_SWIGLU_GU", "model", "MX gate-up paired SwiGLU tensor kernel up to this many rows (Apple10; default 1024)"},
      {"f16.mx_tensor_tile", "LOKINFER_F16_MX_TENSOR_TILE", "model", "MX tensor GEMM tile 64x128 (default) / 64x64 (Apple10)"},
      {"f16.mx_tensor_small_rows", "LOKINFER_F16_MX_TENSOR_SMALL_ROWS", "model", "MX 16-row tensor tiles for 2 .. this many rows (Apple10; default 0)"},
      {"f16.qkv_rmsi", "LOKINFER_F16_QKV_RMSI", "model",
       "decode qkv GEMV shape <SG>x<R> of rmsnorm_gemv_qkv_* (lk_qkv_rmsi_gemv; default 4x4; 4x2, 8x2)"},
      {"f16.q4k_gemv", "LOKINFER_F16_Q4K_GEMV", "model", "Q4_K decode GEMV shape <SG>x<R>[s|v32] (lk_q4k_gemv_ks; s = the subnormal decode; default 4x4s)"},
      {"f16.q6k_gemv", "LOKINFER_F16_Q6K_GEMV", "model", "Q6_K decode GEMV shape <SG>x<R>[s] (lk_q6k_gemv_ks; s = the subnormal decode; default 4x4s)"},
      {"f16.qk_fr_sn", "LOKINFER_F16_QK_FR_SN", "model", "K-quant few-row MMA (2..16 rows): 1 = the subnormal decode (bit-identical weights; default 1)"},
      {"f16.qk_steel_sn", "LOKINFER_F16_QK_STEEL_SN", "model", "K-quant direct tiled GEMM loader (17..1024 rows): 1 = the subnormal decode (bit-identical weights; default 1)"},
      {"f16.qk_big2_min_rows", "LOKINFER_F16_QK_BIG2_MIN_ROWS", "model", "K-quant direct GEMM: the 128x64 tile from this many rows (0 = off; default 512 for Q5_K / Q6_K, 0 for Q4_K)"},
      {"f16.iq4_gemv", "LOKINFER_F16_IQ4_GEMV", "model", "IQ4 decode GEMV (Qwen3.8 IQ4_XS / IQ4_NL matrices): NSGxNR, 4x4 (default), 4x2, 8x2, 8x1, 2x4, 4x8"},
      {"f16.iq4_steel_max_rows", "LOKINFER_F16_IQ4_STEEL_MAX_ROWS", "model", "IQ4 GEMM: 17..N rows on steel tiles with the direct IQ4 B loader (default 1024; 0 = dequantize + f16 GEMM)"},
      {"f16.iq4_big2_min_rows", "LOKINFER_F16_IQ4_BIG2_MIN_ROWS", "model", "IQ4 steel GEMM: the 128x64 tile from this many rows (default 512)"},
      {"f16.iq4_tile", "LOKINFER_F16_IQ4_TILE", "model", "IQ4 steel GEMM tile override (32x32x32 | 64x32x32 | 64x64x32 | 128x64x32; empty = the per-shape rule)"},
      {"f16.iq4_fr", "LOKINFER_F16_IQ4_FR", "model", "IQ4 GEMM for 2-16 rows: 1 = the few-row simdgroup kernel (default), 0 = dequantize + steel GEMM"},
      {"f16.qk_fr_nt2", "LOKINFER_F16_QK_FR_NT2", "model", "K-quant few-row MMA above 8 rows: 1 = column tile NT 2, 0 = NT 4 (default 1 for Q5_K / Q6_K, 0 for Q4_K)"},
      {"f16.q5k_gemv", "LOKINFER_F16_Q5K_GEMV", "model", "Q5_K decode GEMV shape <SG>x<R>[s] (lk_q5k_gemv_ks; s = the subnormal decode; default 4x4s)"},
      {"f16.qk_swiglu_gu", "LOKINFER_F16_QK_SWIGLU_GU", "model",
       "f16.q8_swiglu_gu for the Q4_K / Q6_K ops (lk_f16t_gemm_gu_q4k_nax / _q6k_nax); 0 = off (default)"},
      {"f16.qk_tensor_tile", "LOKINFER_F16_QK_TENSOR_TILE", "model",
       "f16.q8_tensor_tile for the Q4_K / Q6_K ops: 64x128 (default) or 64x64"},
      {"f16.qk_tensor_small_rows", "LOKINFER_F16_QK_TENSOR_SMALL_ROWS", "model",
       "Apple10+: Q4_K / Q6_K GEMMs of 2 .. this many rows on 16-row tensor tiles; 0 = off (default)"},
      {"f16.q80_gemv_nax_rows", "LOKINFER_F16_Q80_GEMV_NAX_ROWS", "model",
       "Apple10+: Q8_0 GEMMs of 2 .. this many rows (<= 16) on the few-row tensor GEMV lk_f16t_gemv[_gu]_q80_nax; 0 = off (default)"},
      {"f16.q80_gemv_nax_vl", "LOKINFER_F16_Q80_GEMV_NAX_VL", "model",
       "int8 per lane and step of lk_f16t_gemv_q80_nax: 16 (default, K % 64) or 32 (_v32, K % 128)"},
      {"f16.q40_gemv", "LOKINFER_F16_Q40_GEMV", "model",
       "Q4_0 (Gemma 4 port) decode GEMV shape <SG>x<R>[v32|s] (as f16.q4_gemv; s = the subnormal nibble decode; default 4x8s, 4x4 = the mask + convert decode)"},
      {"f16.q40_gemv_geglu", "LOKINFER_F16_Q40_GEMV_GEGLU", "model",
       "Q4_0 GeGLU decode GEMV shape <SG>x<R>[v32|s] (default 4x4s)"},
      {"f16.q40_half_dequant", "LOKINFER_F16_Q40_HALF_DEQUANT", "model",
       "1: Q4_0 nibbles -> half exactly + one half fma in the few-row / steel loaders (default; bit-identical weights)"},
      {"f16.q40_geglu_gu", "LOKINFER_F16_Q40_GEGLU_GU", "model",
       "min rows of the Q4_0 GeGLU as one GEMM over a split gate | up weight tile (no float intermediate; default 512, 0 = off)"},
      {"f16.q40_f32_hd", "LOKINFER_F16_Q40_F32_HD", "model",
       "1: the split GeGLU's float-output Q4_0 GEMM uses the half dequant + the aligned variant (default; 0 = float dequant)"},
      {"moe.gu_nr", "LOKINFER_MOE_GU_NR", "model",
       "Gemma 4 MoE expert gate_up + GeGLU GEMV (moe_gateup_geglu_q40_f16_gpu): outputs per simdgroup, 1 / 2 (default) / 4"},
      {"moe.dense_dn_nr", "LOKINFER_MOE_DENSE_DN_NR", "model",
       "Gemma 4 MoE decode dense + routed down combine (lk_moe_dense_down_combine): output rows per simdgroup 1, 2 or 3 (default: moe.dn_nr's value)"},
      {"moe.dn_nr", "LOKINFER_MOE_DN_NR", "model",
       "Gemma 4 MoE expert down + weighted combine GEMV (moe_down_combine_q40_f16_gpu): outputs per simdgroup, 1 / 2 (default) / 4"},
      {"moe.gemv_hx", "LOKINFER_MOE_GEMV_HX", "model",
       "Gemma 4 MoE decode expert GEMVs (+ the T = 1 dense fusions): 1 = subnormal Q4_0 block decode, two fma chains (default; decode -3.5..-6 %, prefill 16 -24 %), 0 = mask + prescaled x"},
      {"moe.grouped_min_t", "LOKINFER_MOE_GROUPED_MIN_T", "model",
       "Gemma 4 MoE experts (moe_experts_q40_f16_gpu): the grouped expert GEMMs (routing map + weight-stationary tiles) from this many tokens; below, the expert GEMVs (default 40)"},
      {"moe.fr_max_t", "LOKINFER_MOE_FR_MAX_T", "model",
       "Gemma 4 MoE experts: below this many tokens (and from moe.fr_min_t) the few-row grouped MMA kernels (weights straight into MMA registers) instead of the tiled grouped GEMMs (default: always; 0 = off)"},
      {"moe.router_ks", "LOKINFER_MOE_ROUTER_KS", "model",
       "Gemma 4 MoE router at one row: one threadgroup per expert, the dot split over 4 simdgroups (4; default 0 = one simdgroup per expert, 4 per threadgroup)"},
      {"moe.router_mma_min_t", "LOKINFER_MOE_ROUTER_MMA_MIN_T", "model",
       "Gemma 4 MoE router (moe_router_opt_g4_f32_gpu): the tiled f32 MMA logits GEMM + per-row RMS factor in the top-k from this many tokens; below, one simdgroup per (expert, 8 rows) (default 32: at 16 rows the MMA grid is 4 threadgroups; 0 = off)"},
      {"moe.fr_min_t", "LOKINFER_MOE_FR_MIN_T", "model",
       "Gemma 4 MoE experts: the few-row grouped kernels from this many tokens (below: the tiled grouped GEMMs with row-fragment skipping; default off)"},
      {"moe.fr", "LOKINFER_MOE_FR", "model",
       "Gemma 4 MoE few-row grouped kernels: \"gu_nt,gu_nsg,dn_nt,dn_nsg\" (8 NT columns per threadgroup, NSG simdgroups splitting K; default 1,1,2,1)"},
      {"moe.grouped_big", "LOKINFER_MOE_GROUPED_BIG", "model",
       "Gemma 4 MoE grouped expert GEMMs: \"64:MIN_T\" = from MIN_T tokens each expert's rows fill whole 64-row tiles (BM 64 kernel) and the rest 16-row tiles (BM 16 kernel, beside it; default \"\" = off)"},
      {"moe.single_max", "LOKINFER_MOE_SINGLE_MAX", "model",
       "Gemma 4 MoE grouped experts: experts with <= this many rows skip the MMA tiles and run GEMVs per row beside them (default 0 = off)"},
      {"moe.post_hoist", "LOKINFER_MOE_POST_HOIST", "model",
       "Gemma 4 MoE end-of-layer norm kernel: 1 (default) = one-row calls on the twin with every operand loaded before the first barrier + the two post-norm sums in one reduction (bit-identical); 0 = the plain kernel"},
      {"moe.router_fuse_topk", "LOKINFER_MOE_ROUTER_FUSE_TOPK", "model", "Gemma 4 one-row MoE router: 1 = the top k in the logits kernel's last threadgroup (no top-k dispatch; bit-identical)"},
      {"moe.grouped_bm", "LOKINFER_MOE_GROUPED_BM", "model",
       "Gemma 4 MoE grouped expert GEMMs: rows per tile 16 / 32 / 64 (0 = default 16)"},
      {"g4.dec_split_keys", "LOKINFER_G4_DEC_SPLIT_KEYS", "model",
       "Gemma 4 decode attention: max keys per split, \"K\" or \"K256,K512\" (0 = no cap; default 128,0)"},
      {"g4.dec_min_splits", "LOKINFER_G4_DEC_MIN_SPLITS", "model",
       "Gemma 4 decode attention: at least this many key splits (>= 16 keys each), \"S256,S512\" (default 1,15)"},
      {"g4.dec_full_split_keys", "LOKINFER_G4_DEC_FULL_SPLIT_KEYS", "model",
       "Gemma 4 decode attention: keys per split once a sliding layer reads its whole window (default 208)"},
      {"g4.dec_mma", "LOKINFER_G4_DEC_MMA", "model",
       "Gemma 4 hd 512 decode attention, one row: 1 = the MMA kernel (8 heads = 8 matrix rows; default), 0 = the vector kernel"},
      {"g4.dec_comb_vec", "LOKINFER_G4_DEC_COMB_VEC", "model",
       "Gemma 4 decode attention split merge: 1 (default) = HD / 4 threads per head with float4 loads (bit-identical); 0 = one simdgroup per head"},
      {"g4.dec_mma_splits", "LOKINFER_G4_DEC_MMA_SPLITS", "model",
       "Gemma 4 MMA decode attention \"MIN,SLO,K,SHI\": from MIN keys, clamp(keys / K, SLO, SHI) key splits (default 512,15,136,60)"},
      {"g4.dec_g6", "LOKINFER_G4_DEC_G6", "model", "hd 256 G 6 decode attention (Qwen3.8): VAR,MIN_SPLITS,SPLIT_KEYS (VAR 0-6 = gs1 / gs2 / gs3 ks1, gs2 / gs3 / gs1 ks2, gs3 ks4; default 4,15,0)"},
      {"g4.pf6_min_rows", "LOKINFER_G4_PF6_MIN_ROWS", "model", "hd 256 G 6 attention (Qwen3.8): the packed-row flash prefill kernel from this many rows (0 = the decode kernel at every row count; default 24)"},
      {"g4.pf6_ml", "LOKINFER_G4_PF6_ML", "model", "hd 256 G 6 flash prefill (bk 16): kp = K / V fragments read by hand from per-lane tile pointers + a pair-interleaved K tile (default), 1 = the same with a row-major K tile, 0 = simdgroup_load; bk 32: kp or the plain kernel"},
      {"g4.pf6_bk32_min_rows", "LOKINFER_G4_PF6_BK32_MIN_ROWS", "model", "hd 256 G 6 flash prefill: the bk 32 kp kernel from this many rows (default 512; 0 = off)"},
      {"g4.pf6_bk", "LOKINFER_G4_PF6_BK", "model", "hd 256 G 6 flash prefill keys per block: 16 (default) or 32"},
      {"q38.gdn_rec", "LOKINFER_Q38_GDN_REC", "model", "Qwen3.8 gdn_rec_opt: v3_NSG (prep + 4-lane recurrence, NSG simdgroups per threadgroup: v3_1 / v3_2 / v3_4, default v3_4) or basic"},
      {"q38.gdn_dec", "LOKINFER_Q38_GDN_DEC", "model", "Qwen3.8 gdn_core_opt: ring (default) = a 4-row conv state (cs f16[4, C]) is the ring, T = 1 in one dispatch; 0 = conv / prep / scan / norm (also any 3-row state)"},
      {"g4.dec_var", "LOKINFER_G4_DEC_VAR", "model",
       "Gemma 4 decode attention variants \"V256,V512\" (kG4DecVar in gemma4_gpu.cpp; default 1,0)"},
      {"g4.pf_min_rows", "LOKINFER_G4_PF_MIN_ROWS", "model",
       "Gemma 4 attention: chunks of at least this many rows use the flash prefill kernel (default 8)"},
      {"g4.pf_blocked256", "LOKINFER_G4_PF_BLOCKED256", "model",
       "Gemma 4 hd 256 sliding prefill attention: chunks of at least this many rows whose keys outrun the window (pos + T > window) and whose ring rows do not wrap run the blocked score + P V path (default 0 = off with the kp flash kernel g4.pf_ml256, else 1024)"},
      {"g4.pf_ml256", "LOKINFER_G4_PF_ML256", "model", "hd 256 G 2 flash prefill (Gemma 4 sliding): kp (default) = K / V fragments by hand + a pair-interleaved K tile, 0 = simdgroup_load, 1 = the same with a row-major K tile"},
      {"g4.pf_bk32_min_rows256", "LOKINFER_G4_PF_BK32_MIN_ROWS256", "model", "hd 256 G 2 flash prefill: the bk 32 kp kernel from this many rows (default 512, 0 = off; kp + bk 16 only)"},
      {"g4.pf_bk256", "LOKINFER_G4_PF_BK256", "model",
       "Gemma 4 flash prefill attention, head dim 256: keys per block, 16 (default) or 32"},
      {"g4.pf_bk512", "LOKINFER_G4_PF_BK512", "model",
       "Gemma 4 flash prefill attention, head dim 512: keys per block, 8 (default) or 16"},
      {"g4.pf_blocked512", "LOKINFER_G4_PF_BLOCKED512", "model",
       "Gemma 4 hd 512 prefill attention: chunks of at least this many rows on the blocked GEMM path (default 512, 0 = off)"},
      {"g4.pf_blocked512_long", "LOKINFER_G4_PF_BLOCKED512_LONG", "model",
       "Gemma 4 hd 512 prefill attention: \"ROWS:KEYS\" = also the blocked GEMM path for chunks of at least ROWS rows whose keys (pos + T) reach KEYS (default off)"},
      {"g4.pf_bq_chunk_mb", "LOKINFER_G4_PF_BQ_CHUNK_MB", "model",
       "Gemma 4 blocked hd 512 prefill attention: score chunk size per dispatch pair in MB (default 64; the scratch slots grow to fit: 256 = a whole kv head up to 8192 keys, 2 x 265 MB)"},
      {"g4.pf_bq_qk", "LOKINFER_G4_PF_BQ_QK", "model",
       "Gemma 4 blocked hd 512 prefill attention, folded score kernel (when g4.pf_bq_hm does not apply): pf16 (default, register prefetch) or bk16"},
      {"g4.pf_bq_bn_long", "LOKINFER_G4_PF_BQ_BN_LONG", "model",
       "Gemma 4 blocked hd 512 prefill attention: P V kernel from g4.pf_bq_long_keys keys, t256 (default: 64 x 128 tiles, 256 threads), h128 (half P on the stock half GEMM loop, 64 x 128 tiles) or 64"},
      {"g4.pf_splits256", "LOKINFER_G4_PF_SPLITS256", "model",
       "Gemma 4 hd 256 G 2 flash prefill (bk 16 kp): \"S,MAXTG,MINKEYS\" = S key splits + a combine when the grid has <= MAXTG threadgroups (default 64) and the last row sees >= MINKEYS keys (default 512); 0 = off"},
      {"g4.pf_bq_e16", "LOKINFER_G4_PF_BQ_E16", "model",
       "Gemma 4 blocked hd 512 prefill attention: 1 = the whole-head score kernel stores exp(S - tile max) as half for the half-P P V (g4.pf_bq_bn_long h128); default 0 = float"},
      {"g4.pf_bq_long_keys", "LOKINFER_G4_PF_BQ_LONG_KEYS", "model",
       "Gemma 4 blocked hd 512 prefill attention: key count from which g4.pf_bq_bn_long applies (default 1536)"},
      {"g4.pf_bq_hm", "LOKINFER_G4_PF_BQ_HM", "model",
       "Gemma 4 blocked hd 512 prefill attention: score GEMM per query head on the lkm::Gemm 64x64x32 core (1, default) or the folded-row kernel (0)"},
      {"g4.pf_bq_bn", "LOKINFER_G4_PF_BQ_BN", "model",
       "Gemma 4 blocked hd 512 prefill attention: P V kernel below g4.pf_bq_long_keys keys, 64 (default: 64 x 64 tiles) or t256"},
      {"g4.pf_bq_overlap", "LOKINFER_G4_PF_BQ_OVERLAP", "model",
       "Gemma 4 blocked prefill attention: 0 (default) every dispatch after a barrier, 1 = P V beside the next chunk's score GEMM, 2 = 1 + all score GEMMs then all P V when every chunk has its own slot"},
      {"g4.pf_bq_slots", "LOKINFER_G4_PF_BQ_SLOTS", "model",
       "Gemma 4 blocked hd 512 prefill attention: scratch slots (score chunks in flight), 2 (default) .. 4"},
      {"f16.q40_k64_tiles", "LOKINFER_F16_Q40_K64_TILES", "model",
       "Q4_0 GEMMs whose 64x64 grid has lo..hi threadgroups use the aligned 32x32x64 tile: \"lo,hi\" (default 200,384) or 0"},
      {"f16.q40_k64_min_n", "LOKINFER_F16_Q40_K64_MIN_N", "model",
       "f16.q40_k64_tiles applies only to Q4_0 GEMMs with N >= this (default 0 = any N)"},
      {"f16.q40_k64_unaligned", "LOKINFER_F16_Q40_K64_UNALIGNED", "model",
       "\"lo,hi\": Q4_0 GEMMs with row / column counts off the 32 grid take the edge-checked 32x32x64 kernel when their 64x64 grid has lo..hi threadgroups (default 0: aligned shapes only, f16.q40_k64_tiles)"},
      {"f16.q40_rms_gemv_fused", "LOKINFER_F16_Q40_RMS_GEMV_FUSED", "model",
       "Q4_0 rmsnorm folded into the decode GEMV (1 = both rms ops, default; 2 = the plain one only; 0 = off)"},
      {"f16.q80_rms_gemv_fused", "LOKINFER_F16_Q80_RMS_GEMV_FUSED", "model",
       "f16.q8_rms_gemv_fused for the Q8_0 ops (1 = both rms ops, 2 = qkv only, 0 = off, default)"},
      {"f16.q8_swiglu_gu", "LOKINFER_F16_Q8_SWIGLU_GU", "model",
       "Apple10+ 8 / 4-bit SwiGLU GEMMs up to this many rows: the gate-up paired tensor kernel lk_f16t_gemm_gu_q8 / q4 "
       "_nax (one kernel; no float [M, 2N] intermediate nor separate SiLU pass); 0 = off (default)"},
      {"f16.q8_swiglu_split", "LOKINFER_F16_Q8_SWIGLU_SPLIT", "model",
       "8-bit gate|up SwiGLU GEMMs up to this many rows: one float-output direct GEMM over the [gate ; up] rows + "
       "lk_f16o_swiglu_rows (one rounding; row chunks of the 36 MB float buffer), instead of the fused kernel's two K "
       "loops per tile (default 1024; 0 = off)"},
      {"f16.q8_tile_big", "LOKINFER_F16_Q8_TILE_BIG", "model",
       "8-bit direct GEMM big tile (rows x weight rows): 64x64 (default, 2x2 simdgroups), 128x64 (4x2), 128x32 (4x1)"},
      {"f16.q8_bk", "LOKINFER_F16_Q8_BK", "model", "8-bit direct GEMM K tile: 32 (default) or 64"},
      {"f16.gemm_few_max_rows", "LOKINFER_F16_GEMM_FEW_MAX_ROWS", "model",
       "[N, K] f16 GEMMs (+ residual / SwiGLU) with 2 <= M <= this (max 16): lk_f16o_gemm_fr (llama.cpp's few-row "
       "8x8 simdgroup-MMA structure: weights straight into registers, K split across the threadgroup's simdgroups); "
       "0 = off (default)"},
      {"f16.swiglu_split", "LOKINFER_F16_SWIGLU_SPLIT", "model",
       "w12 gate|up SwiGLU on the direct path (M > 1): fused (default: both K loops in one kernel) or split (one plain "
       "GEMM over the 2N rows + an elementwise SwiGLU), or a rule of them on rows"},
      {"f16.attn_xpack_max_t", "LOKINFER_F16_ATTN_XPACK_MAX_T", "model",
       "Apple10+: prefill chunks of at most this many rows run the 4-q-head-packed tensor attention (8 simdgroups); 0 = off"},
      {"f16.attn_tensor_xpack", "LOKINFER_F16_ATTN_TENSOR_XPACK", "model",
       "4: the tensor-op prefill attention packs the 4 q heads of a kv head into one threadgroup (one head per simdgroup); 1 = off"},
      {"f16.attn_own", "LOKINFER_F16_ATTN_OWN", "model",
       "lokinfer's own prefill attention (f16_attn_own.metal; q_heads = 4 kv_heads): a variant (GQA-packed sg4 | sg8 | "
       "sg16 | sg8_lzflfhv ...; steel-structure replica rep2hlv ...) or a rule on keys = pos + t picking one per call, "
       "e.g. 'keys<=3072:sg8_lzflfhv; *:rep2hlv' (2026-12-03: parity with MLX); off (default) = the other routes"},
      {"f16.attn_own_rows", "LOKINFER_F16_ATTN_OWN_ROWS", "model",
       "with an f16.attn_own keys rule: a rule on rows = T checked first, choosing an own variant or 'keys' (defer to the "
       "keys rule), e.g. 'rows<=64:sg4_lzflf; *:keys' (2026-12-03: few new rows over a long cache want more threadgroups)"},
      {"f16.attn_own_max_t", "LOKINFER_F16_ATTN_OWN_MAX_T", "model",
       "with f16.attn_own: use the own attention only for prefill chunks of at most this many rows (0 = every chunk)"},
      {"f16.attn_flash2", "LOKINFER_F16_ATTN_FLASH2", "model",
       "prefill attention (T > 1, simdgroup path): lko_flash2 variant bk{8,16,32}_q{0,1}_f{0,1} (bk8: q0_f0, q0_f1, q1_f1) (key tile, Q in "
       "threadgroup memory, load fences); empty / off (default) = lko_flash"},
      {"f16.attn_tensor", "LOKINFER_F16_ATTN_TENSOR", "model",
       "prefill attention (T > 1): 1 = tensor-op flash attention (default; Apple10+ GPUs only, ignored elsewhere), 0 = off"},
      {"f16.attn_tensor_gqa2", "LOKINFER_F16_ATTN_TENSOR_GQA2", "model",
       "tensor-op prefill attention (Apple10+): 1 = both q heads of a kv head per simdgroup, sharing every K / V load "
       "(I4.60d); 0 = one head per simdgroup (default)"},
      {"f16.attn_tensor_sg", "LOKINFER_F16_ATTN_TENSOR_SG", "model",
       "tensor-op prefill attention: simdgroups (16 query rows each) per threadgroup: 1, 2, 4 (default), 8"},
      {"f16.attn_tensor_kb", "LOKINFER_F16_ATTN_TENSOR_KB", "model", "tensor-op prefill attention: keys per block, 32 (default) or 64"},
      {"f16.attn_small_t_rows", "LOKINFER_F16_ATTN_SMALL_T_ROWS", "model",
       "prefill attention with 2 <= T <= this (max 32): T rows of the key-split decode kernel (row r at pos + r) instead of "
       "the flash kernel, which has no key split (warm turns on a long cache); 0 = off; default 8 on the Mac, 0 on the iPhone"},
      {"f16.attn_split_flash_max_t", "LOKINFER_F16_ATTN_SPLIT_FLASH_MAX_T", "model",
       "prefill attention with f16.attn_small_t_rows < T <= this: the flash kernel with a key split (>= 256 keys per split, "
       "<= 16, as the partials scratch allows) + the combine, on caches of >= 32 T + 1024 keys; 0 = off; default 64 on the Mac, 0 on the iPhone"},
      {"f16.swiglu_one_loop", "LOKINFER_F16_SWIGLU_ONE_LOOP", "model",
       "prefill SwiGLU GEMM (steel, default 64x64 / 32x32 tiles): 1 = one K loop staging A once for both gate and up tiles; 0 = two loops (default)"},
      {"f16.attn_tensor_aligned", "LOKINFER_F16_ATTN_TENSOR_ALIGNED", "model",
       "tensor-op prefill attention (variant 7): 1 (default) = the compile-time aligned kernel when (pos + t) % 32 == 0 "
       "(unguarded key-block loads, MLX's align_K), 0 = always the guarded kernel"},
      {"f16.attn_tensor_qr", "LOKINFER_F16_ATTN_TENSOR_QR", "model",
       "tensor-op prefill attention: 1 = variant 7 with Q re-read from device per KV block (frees Q registers; 2026-12-03)"},
      {"f16.attn_tensor_variant", "LOKINFER_F16_ATTN_TENSOR_VARIANT", "model",
       "tensor-op prefill attention (KB = 32) variant bits: 1 = block pointer advance (bit-identical), 2 = lazy rescale "
       "(threshold 8, log2 domain), 4 = scale folded into the exponent's fma; bits combine (1..7; default 7); 0 = original; hd-64 experiments (f16_tensor.metal): 262151 / 524295 / 786439 = 7 "
       "with K / V / both passed to matmul2d as device tensor views (2026-12-08); hd 64 block-uniform kernels (2026-12-08/09, "
       "every simdgroup walks the threadgroup's key blocks): blk / blkp (relaxed / lossless), blkq / blkpq (+ Q K^T of a key "
       "block as ONE matmul2d(16, 32, 64), K as a device view), blkpqf (blkpq + exact softmax savings: max on raw scores, "
       "scale folded into exp2, O rescale skipped when no max moved; iPhone default), blkpqv / blkpqw / blkpqh (one big P V "
       "op: rejected), b64 (64-key blocks: rejected); other head dims keep 7"},
      {"f16.attn_blk_small", "LOKINFER_F16_ATTN_BLK_SMALL", "model",
       "\"a-b:sg\": hd-64 prefill chunks of a..b rows skip the 4-head-packed kernel (f16.attn_xpack_max_t) and run the "
       "block-uniform kernel (f16.attn_tensor_variant blk*) with sg simdgroups per threadgroup (2026-12-10); empty = off"},
      {"f16.attn_blk_sg", "LOKINFER_F16_ATTN_BLK_SG", "model",
       "simdgroups per threadgroup for the hd-64 block-uniform attention kernels (f16.attn_tensor_variant blk*): 1, 2, 4 "
       "(default), 8; other head dims keep f16.attn_tensor_sg"},
      {"f16.w12_tensor", "LOKINFER_F16_W12_TENSOR", "model",
       "w12 GEMMs above f16.w12_direct_max_rows on Apple10+ GPUs: 1 = tensor ops on the 12-bit planes (default), 0 = unpack + f16 GEMM"},
      {"f16.w12_tensor_max_rows", "LOKINFER_F16_W12_TENSOR_ROWS", "model",
       "w12 tensor-op GEMM (Apple10+) up to this many rows (default 112; iPhone 2026-11-10: T = 90 -9.3 %, T = 149 +11 %); above, unpack + f16 GEMM"},
      {"f16.attn_tensor_window", "LOKINFER_F16_ATTN_TENSOR_WINDOW", "model",
       "encoder window attention: 1 = tensor ops on Apple10+ GPUs (default; ignored elsewhere), 0 = simdgroup-matrix kernel"},
      {"f16.tensor_96", "LOKINFER_F16_TENSOR_96", "model", "Apple10+ tensor-op GEMM: 1 = a 64x96 tile when N % 96 == 0 and N % 128 != 0 (opt-in: Qwen enc 30 s -0.4 %, noise), 0 (default)"},
      {"f16.gemv_w12_rmsop", "LOKINFER_F16_GEMV_W12_RMSOP", "model",
       "w12 decode GEMV shape of the rmsnorm ops (qkv, gate|up) after their separate rmsnorm (default: f16.gemv_nk)"},
      {"f16.w12_tensor_shared", "LOKINFER_F16_W12_TENSOR_SHARED", "model",
       "Apple10+: w12 GEMMs above f16.w12_tensor_max_rows on the shared-B-tile tensor kernel (1) or unpack + f16 GEMM (0, default)"},
      {"f16.w12_path", "LOKINFER_F16_W12_PATH", "model",
       "w12 GEMMs with M > 1, a tune rule on rows (direct / tensor / shared / unpack), e.g. 'rows<=32:direct; rows<=112:tensor; *:unpack' (default built from f16.w12_direct_max_rows / f16.w12_tensor_max_rows)"},
      {"f16.im2col_v8", "LOKINFER_F16_IM2COL_V8", "model", "audio_cnn im2col: 1 = 16 bytes per thread (default), 0 = 8"},
      {"f16.attn_hd_split", "LOKINFER_F16_ATTN_HD_SPLIT", "model",
       "prefill attention (T > 1, HD 128): 1 = two simdgroups per query block, each half the head dim (default 0)"},
      {"gpu.resident_at_load", "LOKINFER_GPU_RESIDENT_AT_LOAD", "model",
       "1 (default): commit + request GPU residency of the model's buffers when it is created (load pays ~240 ms per "
       "2.6 GB instead of the first call), 0: on the first call"},
      {"f16.gemm_few2_max_rows", "LOKINFER_F16_GEMM_FEW2_MAX_ROWS", "model",
       "17 <= M <= N (up to 48): [N, K] GEMMs on lk_f16o_gemm_fr2 (few-row MMA with staged activations, all rows in one "
       "block: weights read once); 0 = off (default)"},
      {"f16.gemm_frag16", "LOKINFER_F16_GEMM_FRAG16", "model",
       "1: tiled f16 GEMMs (default 64x64 / 32x32 tiles, plain + SwiGLU) keep A / B register fragments in half with float "
       "accumulators (exact: half x half fits in float); 0 = float fragments (default)"},
      {"f16.swiglu_il", "LOKINFER_F16_SWIGLU_IL", "model",
       "fused SwiGLU GEMMs on [N, K] weights run lk_f16o_gemm_swiglu_il_<tile> (gate / up rows interleaved by the loader: one "
       "accumulator set): 64x64x16_1x2, 64x64x32_2x2, 32x64x32_2x2, 32x32x32_2x2; empty / off (default) = the two-loop kernel"},
      {"f16.cert_dense", "LOKINFER_F16_CERT_DENSE", "model",
       "1: lm_head_argmax_cert_opt runs the dense head (f16.lm_head_ks kernel) + lk_argmax_f32 instead of the 6-bit screen "
       "(same token bit for bit; faster on the M2 Max); 0 (default) = the certified screen"},
      {"f16.gemm_aligned", "LOKINFER_F16_GEMM_ALIGNED", "model",
       "1 (default): tiled f16 GEMMs (lk_f16o_gemm) whose M, N, K are tile multiples run the aligned variant (function "
       "constant 41: no edge code, fewer registers); 0 = always the edge-checked kernel"},
      {"f16.rope_kv_v4", "LOKINFER_F16_ROPE_KV_V4", "model",
       "1: rope_kv_opt (head dim 128) runs lk_f16o_rope_kv_v4_hd128 (half4 per thread, 16 threads per head; bit-identical); "
       "0 (default) = the half2-per-lane kernel"},
      {"f16.cert_k", "LOKINFER_F16_CERT_K", "model",
       "lm_head_argmax_cert_opt survivor cap: 256 (default), 16384 or 32768 (rows above the cap fall back to every row; a hard "
       "token on Llama 8B leaves ~8k survivors)"},
      {"f16.gemv_nk", "LOKINFER_F16_GEMV_NK", "model",
       "[N, K] / w12 GEMV shape <simdgroups>x<columns per simdgroup>: 4x2 (default), 8x2, 4x4, 2x4, 8x4, 16x2, 16x4"},
      {"f16.lm_head_w12", "LOKINFER_F16_LM_HEAD_W12", "model",
       "w12 tied LM head GEMV shape <simdgroups>x<rows per simdgroup>: 8x4 (default), 4x2, 8x2, 4x4"},
      {"f16.rms_gemv_fused", "LOKINFER_F16_RMS_GEMV_FUSED", "model",
       "[N, K] / w12 decode: 1 = rmsnorm inside each GEMV threadgroup, 2 = f16 [N, K] only: rmsnorm folded into one pass of the K-split GEMV (lk_f16o_rmsi_gemv_ks), 0 = a separate rmsnorm dispatch (default)"},
      {"f16.w12_direct_max_rows", "LOKINFER_F16_W12_DIRECT", "model",
       "w12 GEMMs up to this many rows read the 12-bit tiles directly; above: unpack to f16 scratch + f16 GEMM (default 32)"},
      {"f16.w12_bk", "LOKINFER_F16_W12_BK", "model", "K tile of the direct w12 GEMM: 32 (default) or 64 (K % 64 == 0)"},
      {"f16.w12_big_min_rows", "LOKINFER_F16_W12_BIG", "model", "w12 direct GEMM: 64x64 tiles from this many rows (default 1024)"},
      {"f16.rms_gemv_fused_kn", "LOKINFER_F16_RMS_GEMV_FUSED_KN", "model",
       "[K, N] decode rmsnorm_gemm ops: 1 = rmsnorm inside each GEMV threadgroup (default), 0 = a separate dispatch"},
      {"f16.gemv_nk_rms", "LOKINFER_F16_GEMV_NK_RMS", "model",
       "the same for the rmsnorm-prologue GEMVs (bigger threadgroups amortize the prologue): default 16x4"},
      // megakernels (megakernels/, built with LOKINFER_BUILD_MEGAKERNELS=ON; docs/megakernels/)
      {"mk.groups", "LOKINFER_MK_GROUPS", "model",
       "persistent megakernels: threadgroups in the grid (default: the pipeline's recommendedPersistentThreadgroupsPerGrid)"},
      {"mk.spin", "LOKINFER_MK_SPIN", "model",
       "persistent megakernels: polls before a grid barrier gives up (sets the timeout flag; default 4194304)"},
      {"mk.variant", "LOKINFER_MK_VARIANT", "model",
       "Llama-3.2-1B decode megakernel diagnosis: '' (the kernel), noattn (no attention body: WRONG outputs, timing "
       "only), plain (no persistent / forward-progress attributes: timing only) minimal (the phase loop compiled "
       "empty) or pXX (only the loop parts of hex mask XX compiled in: bits 0-5 phases, 6 barrier, 7 debug stop; bit 8 no embedding, 9 no "
       "final norm): timing only"},
      {"mk.skip_phases", "LOKINFER_MK_SKIP_PHASES", "model",
       "Llama-3.2-1B decode megakernel diagnosis: bitmask of phases (1 qkv, 2 attention, 4 combine, 8 O, 16 gate/up, "
       "32 down) whose work is skipped, barriers kept; 64 = no grid barriers between phases, 128 = the bare phase loop: WRONG outputs, timing only "
       "(default 0)"},
      {"mk.preload", "LOKINFER_MK_PRELOAD", "model",
       "Llama-3.2-1B decode megakernel: rows per simdgroup (1-15) of the next GEMV phase's weights touched between each "
       "grid barrier's arrive and wait, so DRAM keeps streaming through the wait; + 16 = not the spinning simdgroup 0; "
       "+ 32 = also before a dispatch that ends inside the step exits; + 64 = groups with less attention / combine "
       "work than others touch further O rows meanwhile (bits 8-11: rows, 0 = 4); 0 = off (default 3186 = 2 rows + 16 + "
       "32 + 64 + 12 idle rows: K6 v3 iPhone A/B x0.983 / 0.989 / 0.988 at 114 vs x0.975 / 0.980 / 0.980 off; 12 rows -0.03 ms)"},
      {"mk.head", "LOKINFER_MK_HEAD", "model",
       "Llama-3.2-1B decode megakernel (python/lokinfer/megakernels/llama3_1b.py build_decode): 1 = the certified LM head "
       "inside the megakernel's dispatch (default; llama3_1b_step_mk_gpu, K6 v12: -0.1 ms); 0 = the graph's "
       "lm_head_argmax_cert_opt after it; "
       "2 = in the megakernel with every row rescored (the fallback path: tests)"},
      {"mk.attn_splits", "LOKINFER_MK_ATTN_SPLITS", "model",
       "Llama-3.2-1B decode megakernel: the decode attention's split count (each split one unit per kv head; chunk = "
       "ceil(keys / splits)); 0 = the graph's f16.attn_keys_per_split rule (default 3: fewer, longer units win in the "
       "persistent grid)"},
      {"mk.phases_per_dispatch", "LOKINFER_MK_PHASES_PER_DISPATCH", "model",
       "Llama-3.2-1B decode megakernel: phases (6 per layer: qkv, attention, combine, O, gate/up, down) per persistent "
       "dispatch (default 96 = the whole step in one dispatch, K6 v10: with plain-pointer stores long dispatches no "
       "longer slow down; 6 = a layer, the default on GPUs without persistent support (the Mac's one-group fallback, "
       "where a whole step per dispatch can hit the GPU watchdog))"},
  };
  return k;
}

namespace {
const RuntimeSetting* findSetting(std::string_view key) {
  for (const RuntimeSetting& s : runtimeSettings())
    if (key == s.key) return &s;
  return nullptr;
}
}  // namespace

std::string RuntimeOptions::get(std::string_view key, std::string_view def) const {
  if (const RuntimeSetting* s = findSetting(key))
    if (const char* e = std::getenv(s->env); e && *e) return e;
  if (key == "gpu.replay" && gpuReplay >= 0) return std::to_string(gpuReplay);
  if (auto it = settings.find(std::string(key)); it != settings.end()) return it->second;
  return std::string(def);
}

int64_t RuntimeOptions::getInt(std::string_view key, int64_t def) const {
  std::string v = get(key);
  if (v.empty()) return def;
  char* end = nullptr;
  long long x = std::strtoll(v.c_str(), &end, 10);
  return end && *end == 0 ? x : def;
}

double RuntimeOptions::getDouble(std::string_view key, double def) const {
  std::string v = get(key);
  if (v.empty()) return def;
  char* end = nullptr;
  double x = std::strtod(v.c_str(), &end);
  return end && *end == 0 ? x : def;
}

Status validateRuntimeOptions(const RuntimeOptions& opts) {
  for (const auto& [k, v] : opts.settings) {
    if (findSetting(k)) continue;
    std::string known;
    for (const RuntimeSetting& s : runtimeSettings()) known += std::string(known.empty() ? "" : ", ") + s.key;
    return Status::error("unknown runtime setting '" + k + "' (known: " + known + ")");
  }
  return Status::ok();
}

std::string kernelSetting(const PrepareCtx& pc, std::string_view key, std::string_view def) {
  if (pc.options) return pc.options->get(key, def);
  rt::RuntimeOptions none;
  return none.get(key, def);
}

}  // namespace lk::rt
