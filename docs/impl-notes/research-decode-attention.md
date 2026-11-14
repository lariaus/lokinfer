# Research: decode attention (T = 1) on Apple GPUs (2026-11-11, I4.17)

Online pass before touching `lk_f16o_attn_decode` (sources read on GitHub main / master).

## What others do

| project | K/V load | split / parallelism | numbers |
|---|---|---|---|
| MLX `sdpa_vector_2pass_1` ([sdpa_vector.h](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/sdpa_vector.h)) | device -> registers, D/32 per lane (8 B at hd128), TK = 4 keys' K and V loads issued before the math; one online-softmax update per key | keys interleaved over `blocks` threadgroups per kv head; Max-class GPUs 128 blocks (256-1024 at long N), Base / Pro / phones 32-64 ([dispatch](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/scaled_dot_product_attention.cpp)) | — |
| MLX `_gqa` variant ([PR 4077](https://github.com/ml-explore/mlx/pull/4077)) | same, each simdgroup computes several q heads of one kv head | used only for gqa 8 / 12 / 16, N >= 8192 | 1.07-1.31x on M5; "8 heads per simdgroup spills at hd128, 4 is right"; [PR 4685](https://github.com/ml-explore/mlx/pull/4685): on M5 Max the duplicated per-head path beats it by 4-10 % (sibling simdgroups reading the same addresses hit cache) |
| MLX [PR 4294](https://github.com/ml-explore/mlx/pull/4294) (unmerged) | single 8 B / 16 B vector loads, softmax per 4-key tile, rescale skipped when the max doesn't rise, contiguous chunks | `blocks = clamp(roundup32(L / 256), ..., 256)` | 1.41x at 16k on M3 Ultra |
| MLX [issue 3837](https://github.com/ml-explore/mlx/issues/3837) (user kernel, closed) | `uint4` staging of K/V rows through threadgroup memory | split kernel | 1.52x on M1 Ultra (hd256); fp16 accumulators without staging matched it; on M5 staging is not needed (dynamic caching since M3) |
| llama.cpp `flash_attn_ext_vec` ([fa_vec_common.metal](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/kernels/fa_vec_common.metal)) | `half4` device -> registers; only Q, scores, O in threadgroup memory | nwg = 32 fixed, nsg 1-4, 32-key chunks round-robin, one head per threadgroup; per-family (Q, NE) table ([PR 25750](https://github.com/ggml-org/llama.cpp/pull/25750)) | GQA bundling ([PR 30728](https://github.com/ggml-org/llama.cpp/pull/30728), open): +8-48 % at 32k-100k on M4 Max, nothing at 4k, too-large groups latency-bound |
| FlashInfer decode ([decode.cuh](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/decode.cuh)) | `cp.async` 16 B into a 2-stage shared-memory ring | `kv_chunk = max(ceil(N / (max_grid / kv_heads)), 256)`: grid sized to the device | — |
| FlashDecoding ([flash_api.cpp](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/flash_api.cpp) `num_splits_heuristic`) | — | smallest split count within 85 % of the best wave efficiency | — |
| metal-flash-attention | no decode kernel; [issue 12](https://github.com/philipturner/metal-flash-attention/issues/12): GEMV-like work is bandwidth bound, copy llama.cpp's | — | — |

No async copy on Apple GPUs (`simdgroup_async_copy` M1 / M2 only, [MFA issue 11](https://github.com/philipturner/metal-flash-attention/issues/11)),
so staging only pays where register pressure forces it (M1 / M2).

## Ours vs that

`lk_f16o_attn_decode` already does what MLX main and PR 4294 do: contiguous key chunks, 8 B per lane, 4 keys' K / V
loads issued before the math (UN = 4), one softmax update per 4-key tile, duplication-free GQA (G = 2 q heads per
threadgroup, 8 simdgroups on disjoint keys), splits auto = ceil(n / 128) capped at 16.

## Measured (Mac M2 Max, 30 GPU cores, in-model per-kernel timestamps, Qwen decode)

| variant | C = 480 | C = 4096 | C = 15600 |
|---|---|---|---|
| base (auto splits, UN 4) | 19.4 us, 102 GB/s | 66 us, 254 GB/s | 208 us, 307 GB/s |
| keys / split 32 / 64 / 128 | 24.3 / 19.9 / 19.7 us | 78-80 us | 216-219 us |
| keys / split 512 / 2048 | — | 68 / 78 us | 212 / 222 us |
| 19 splits (152 TGs) | — | 77 us | 209 us |
| UN = 8 / UN = 2 | 21.3 / 20.3 us | 73.6 / 69.0 us | 228 / 211 us |

The auto split count and UN = 4 are the best measured. Ceiling: the LM head reaches 375 GB/s on the same machine,
so C = 15600 has ~40 us per call (~1.1 ms per token over 28 layers) left; C = 480 is fixed-cost bound (2 MB per call
in 19 us), the second (combine) dispatch + barrier being part of it.
