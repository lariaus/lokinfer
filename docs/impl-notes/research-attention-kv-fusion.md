# Research: attention / KV-cache / fusion in production engines vs lokinfer (Qwen3-ASR LM)

Status: research only (2026-11-11). Nothing was built or measured for this note. Covers the guide sections "Use more
optimal KV Cache", "Consider Fusing the MLP block", "Consider fusing more the attention", "Fuse a lot more kernels"
and "General kernel fusion optimization" (todo I4.1 / I4.2 / I4.4, P10 reopened). Every claim carries its source;
lines marked **(inference)** are my reasoning, not something a source measured.

Our baseline (from docs/kernels/attention.md, phase2-fusion-and-io-audit.md): KV `[layer][K/V][pos][8 x 128]` f16,
preallocated; 9 dispatches per decode layer; decode attention 6.19 ms = 40 % of the C = 15600 step at 289 GB/s
(77 % of the 375 GB/s peak, ~85 % of the measured 341 GB/s streaming read); dispatch removal measured 0 % on the Mac.

---

## 1. Sources and key findings

### vLLM
- Fusion passes, with the gains vLLM itself quotes (https://docs.vllm.ai/en/v0.32.0/design/fusions/):
  - QK-norm + RoPE (`fused_qk_norm_rope`, CUDA sm80+): **2-3 % E2E, low num_tokens, OFF by default** because it
    is slower than unfused on H100 (issue #34391, https://www.goodfirstissue.org/vllm-project/vllm/issues/34391).
  - RoPE + KV-cache write (`fuse_rope_kvcache`): **ROCm / AITER only, 2-4 % E2E, only for num_tokens <= 256**. The
    pass's source comment says large-batch prefill is compute-bound, so two separate kernels are better there
    (https://docs.vllm.ai/en/stable/api/vllm/compilation/passes/fusion/rope_kvcache_fusion/).
  - QK-norm + RoPE + KV write in one AITER kernel (`fused_qk_norm_rope_and_unified_kv_cache_update`), ROCm only,
    same token threshold
    (https://docs.vllm.ai/en/latest/api/vllm/compilation/passes/fusion/qk_norm_rope_kvcache_fusion/).
  - The other passes (AllReduce + RMSNorm 5-20 %, norm + quant 1-4 %, SiLU-mul + quant 1-4 %, attention + quant
    3-7 %) are TP- or FP8-specific. They don't apply to us.
- Default Qwen3 kernels (source checked: `vllm/model_executor/models/qwen3.py`, `layers/layernorm.py`,
  `v1/attention/backends/flash_attn.py`): `fused_add_rms_norm` (residual add + RMSNorm), merged `qkv_proj`,
  q_norm / k_norm (Inductor fuses the split + both norms into one kernel), `rotary_embedding`,
  `reshape_and_cache_flash` (KV write, separate), FlashAttention, `o_proj`, `fused_add_rms_norm`, merged
  `gate_up_proj`, `SiluAndMul`, `down_proj`.
- The PyTorch / Helion post lists the exact Qwen3 kernel sequence after Inductor fusion: 11 kernels per layer in FP8
  (https://pytorch.org/blog/portable-vllm-model-inference-kernels-in-helion/). Its Helion `fused_qk_norm_rope` is
  1.38x / 1.20x faster than torch.compile / the CUDA op on H100 at the kernel level. All Helion kernels together
  give ~1.05x E2E on Qwen3-1.7B (H100).

### SGLang / FlashInfer
- SGLang Qwen3 (source: `python/sglang/srt/models/qwen3.py`, `models/utils.py`): on CUDA, a table-based fused
  QK-norm + RoPE in place (`table_qk_norm_rope_`). For **prefill it is opt-in only** (`enable_prefill_qk_norm_rope`,
  limited to sm90, head 128, FA3 / FlashInfer). The KV write is done by the attention backend (`save_kv_cache`).
  For some models, on CUDA with a bf16 pool, the KV write is fused into the RoPE kernel (`fused_set_kv_buffer`). On
  ROCm, AITER's `fused_qk_norm_rope_cache_pts_quant_shuffle` does norm + RoPE + KV write in one kernel.
- FlashInfer paper (https://arxiv.org/html/2501.01005v2):
  - **GQA head-group fusion**: one threadblock per KV head, with the q heads folded into the query-length dimension
    so one K/V load serves the whole group. The paper says this matters most for short query lengths.
  - Split-KV with a load-balanced scheduler and the associative "attention state" merge.
  - **Vector-sparse / page-size-1 KV is within 1 % of dense for decode** (~10 % gap for prefill).
  - Fused RoPE-in-attention gets 1.6-3.7x higher bandwidth utilization than unfused RoPE + attention, in the
    StreamingLLM setting where K must be re-rotated.
- FlashInfer KV layouts (https://docs.flashinfer.ai/tutorials/kv_layout.html): NHD (token-major, like ours) and HND
  (head-major). For fp16 there is **"no significant performance difference"**. HND is "more friendly" for
  low-precision (fp8) KV.
- FlashInfer `fused_add_rmsnorm` / `silu_and_mul` are the norm and activation kernels behind SGLang and TRT-LLM's
  PyTorch flow (https://docs.flashinfer.ai/api/norm.html).

### TensorRT-LLM
- GPT attention doc (https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html):
  - Context phase: RoPE preprocessing and KV-cache population run as **separate kernels**, then fused FMHA.
  - Generation phase: the **masked MHA kernel does QKV bias + RoPE + (de)quant on the fly**.
  - **Multi-block mode** (split-K) is on by default since 0.13. It helps when batch x heads < number of SMs, above
    a minimum token count.
  - The contiguous KV layout is `[B, 2, heads, max_seqlen, head_dim]` (**head-major**). Paged blocks hold 8-128
    tokens. INT8 / FP8 KV is dequantized on the fly inside attention.
- Source confirms the full decode fusion (`decoderMaskedMultiheadAttentionTemplate.h`, read via the GitHub API):
  `apply_rotary_embedding(q, k, ...)` on the current token, then "Write the K values to the global memory cache"
  (line ~2183) and the V write, all in the attention kernel. K cache layout `[B, H, Dh/x, L, x]` with x = 16 B
  chunks (`mmha_notes.md`): a K-transposed-in-16-B-chunks layout so threads walking L coalesce.
- PyTorch flow, Qwen3 (`tensorrt_llm/_torch/models/modeling_qwen3.py`, `attention/qk_norm_attention.py`):
  `fuse_qk_norm_rope=True` by default, which runs one `fused_qk_norm_rope` kernel in place on qkv and turns off
  RoPE-in-attention. RMSNorm is called as `norm(hidden, residual)` (fused add + norm).
- `gemm_swiglu` plugin (gate + up + SwiGLU in one GEMM; FP8 on Hopper only): **~1 % throughput** on Llama-3.3-70B
  (https://nvidia.github.io/TensorRT-LLM/legacy/performance/performance-tuning-guide/fp8-quantization.html).

### llama.cpp
- Metal fusion table (source: `ggml/src/ggml-metal/ggml-metal-fusion.{h,cpp}`):
  - Fused: NORM / RMS_NORM + MUL (+ ADD), ADD chains, MUL_MAT + ADD (residual in the few-row MMA store), plus
    MoE / SSM-specific patterns.
  - **No** RoPE + SET_ROWS, **no** GLU-into-matmul and **no** QKV merging on Metal.
- CUDA:
  - `rope + set_rows` fusion: **~1.01x tg** on RTX 4090 (https://github.com/ggml-org/llama.cpp/pull/16884).
    Vulkan version: ~2 % tg (https://github.com/ggml-org/llama.cpp/pull/16769). The Vulkan follow-up #16977 chains
    rms_norm + mul + rope + set_rows, "seen in Qwen3".
  - GEMV fusion of gate/up + GLU (+ bias): 1.02-1.08x tg (https://github.com/ggml-org/llama.cpp/pull/16715).
  - All CUDA tg fusions together: 1.17-1.43x on MoE models. The post's own note: no single PR adds more than 10 %
    (https://github.com/ggml-org/llama.cpp/discussions/17621).
- Metal flash attention (`kernels/fa_vec_common.metal`, `ggml-metal-ops.cpp`, `ggml-metal-tuning.{h,cpp}`):
  - The vec kernel is used for < 20 query rows. Q is held in threadgroup memory. C = 32 cache rows per simdgroup
    iteration.
  - **nwg = 32 workgroups split the KV**, followed by a reduce kernel.
  - A **per-Apple-GPU-family tuned table** (keys: dtype, dk, dv, KV-length bucket <1k/4k/16k, query rows) picks
    Q (queries per threadgroup) and NE (elements per lane). For M2 (Apple8) with dk = dv = 128 decode, the
    baseline is NE = 1.
  - Quantized KV (q8_0, q4_x) is read directly by the vec kernel for decode. Batches >= 32 rows dequantize to an f16
    scratch first (PR #27390 ref in source).
  - There is a separate tensor-op FA kernel (`fa_tensor.metal`) for Metal 4 devices.
- KV layout: token-major per layer, like ours.

### MLX / mlx-lm
- mlx-lm Qwen3 (`mlx_lm/models/qwen3.py`):
  - Separate q / k / v / o, gate / up / down matmuls.
  - `RMSNorm` on q and k, `rope` on q and k, `cache.update_and_fetch` (slice-assign copies), `scaled_dot_product_attention`.
  - A compiled `swiglu` elementwise kernel.
  - About 17 dispatches per layer.
- mlx-lm KV cache (`mlx_lm/models/cache.py`):
  - Layout **(B, kv_heads, L, head_dim), head-major**, grown in steps of 256 tokens by concatenation.
  - `QuantizedKVCache` defaults to 8 bits, group 64.
- MLX decode SDPA (`mlx/backend/metal/kernels/sdpa_vector.h`, `scaled_dot_product_attention.cpp`):
  - `sdpa_vector`: one 1024-thread threadgroup per q head, 32 simdgroups striding keys, K/V read straight into
    registers, float accumulators.
  - `sdpa_vector_2pass` is chosen for Max / Ultra ('d' / 's') at >= 1024 keys, or GQA at >= 4096 keys. The
    threadgroup holds the whole GQA group (one simdgroup per q head), with TK = 4 keys prefetched into registers.
  - Block count is device-class tuned: 'd' (Max) starts at 128 blocks and goes to 512-1024 for long contexts with
    many simdgroups. Other devices use 32 / 64.
  - `sdpa_vector_2pass_1_gqa` (>= 8192 keys, GQA 8 / 12 / 16, D 128): each simdgroup handles HPT q heads, so each
    K/V value is read G / HPT times.
  - Comments: "M1/M2 do not have enough threads per threadgroup for default TK=4" (a `_tk1` variant for D = 256).
- MLX issue #3837, decode SDPA at 100k context (https://upd.dev/ml-explore/mlx/issues/3837), contributor
  measurements, no maintainer reply:
  - Stock 2-pass on M1 Ultra: 189 GB/s (28 % of a 676 GB/s reduction).
  - A hand-written split-S kernel with **K/V staged in threadgroup memory**: 290 GB/s (1.52x). A load-only version
    of the same structure: 475 GB/s.
  - A register-resident GQA variant was 85 GB/s on M1 (register pressure), and matched the TG-staged one with fp16
    accumulators. On M3+ (dynamic caching) the register version had no such problem: "shared-memory staging may be
    better on pre-M3 chips".
  - On M5 Max, efficiency rises with context (26 % at 8k, 64 % at 100k) because of a fixed ~0.3 ms per-call cost
    at low KV-head counts.

### Flash-Decoding family (papers / posts)
- Flash-Decoding (https://pytorch.org/blog/flash-decoding/): split KV, per-split log-sum-exp, a reduce kernel. At
  batch 1, attention time is flat up to 64k; up to 50x faster attention than FA2 and 8x E2E at long context
  (A100, CodeLlama-34B).
- FlashDecoding++ (https://arxiv.org/abs/2311.01282): a unified max value removes synchronized rescaling, which they
  put at ~20 % of attention; 1.14x decode from the pipelining.
- LeanAttention (https://arxiv.org/html/2405.10480v1): stream-K partitioning of decode attention, 2.6x average over
  FA2.
- PyTorch INT4 GQA decode (https://pytorch.org/blog/int4-decoding/):
  - **The naive low-bit-KV kernel gave zero latency gain** despite reading 4x fewer bytes: INT4 reached 262 GB/s
    against 965 GB/s for BF16.
  - It took 10 kernel optimizations to get 1.5-1.7x over BF16 Flash-Decoding. Unrolled K loads (+7 %), V prefetch
    (+~7 %), vector loads, removing local-memory spills, and padding / swizzling shared memory were each worth 4-17 %.
- Megakernel, Llama-1B batch-1 decode (https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles):
  - Instruction list: RMSNorm + QKV + RoPE, attention (+ reduction), O-proj + residual, RMSNorm + up / gate + SiLU,
    down + residual.
  - **Gate|up → down dependency handled by 4 chunks with global-memory counters.**
  - 78 % of bandwidth on H100; 1.5x over SGLang and 2.5x over vLLM.
  - Gains come from launch cost (~1.3-2.1 us per kernel), tail effects, and prefetching the next op's weights. Of
    600 us on B200, 250 us are still activation store / sync / load.
- FlashFuser (https://arxiv.org/html/2512.12949v1): whole-FFN fusion needs the intermediate on chip. It uses H100
  distributed shared memory (clusters) to get past the 227 KB SMEM limit: 1.24x E2E on average, with "limited room"
  for large compute-bound models. Fusion "fails" once intermediates exceed on-chip capacity.

### Apple-specific
- metal-flash-attention (https://github.com/philipturner/metal-flash-attention): register pressure dominates. It
  uses intentional spilling at large D and a third blocking dimension along D. Forward ALU utilization is 85-86 %
  on M1 and 82-94 % on M3. It has no decode kernel.
- Draw Things MFA v2.5 on neural accelerators (https://releases.drawthings.ai/p/metal-flashattention-v25-w-neural):
  up to 4.6x pipeline speed on M5 vs M4; "A19 Pro rivals M3 Pro"; NA shaders take 10 s+ to specialize. No
  attention-only numbers.
- WWDC26 session 330 (https://developer.apple.com/videos/play/wwdc2026/330): FlashAttention with `matmul2d`
  cooperative tensors. Each simdgroup owns full S rows (softmax without cross-simdgroup traffic). `reduce_rows` and
  `map_iterator` do the softmax. **S is reused directly as the left input of P·V when
  `is_compatible_as_left_input` holds**, otherwise it round-trips through threadgroup memory. NA is "for dense
  compute-bound work such as prefill".
- BaseRT (https://huggingface.co/blog/basecompute/basert-release): fuses "along the attention path and inside the
  FFN" (no list given); KV "pre-sized to max context, laid out for coalesced attention reads"; decode 1.05-1.35x
  over MLX on M4 Pro (largest on 0.6-1B models).
- "Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon"
  (https://neurips.cc/virtual/2026/171267): public Metal has no async copy and batch-1 decode makes serving
  mechanisms inapplicable. Ported CUDA kernels give up to 1.20x decode.
- MLX #3789 (unreviewed claim): FP8 (E4M3) KV cache gives +8-12 % decode on 7B models.

---

## 2. Fused-kernel list per engine (Qwen3 / Llama-style layer)

Kernels per decoder layer, default configuration, f16 / bf16 weights (no FP8 quant kernels, no TP all-reduce).

| step | vLLM (CUDA) | SGLang (CUDA) | TRT-LLM (PyTorch flow) | MLX (mlx-lm) | llama.cpp Metal | **lokinfer decode** | **lokinfer prefill** |
|---|---|---|---|---|---|---|---|
| pre-attn norm | fused_add_rms_norm (residual add + norm) | fused_add_rmsnorm | RMSNorm(x, residual) fused | rms_norm (+ separate add) | rms_norm+mul(+add) | rmsnorm (separate on purpose) | rmsnorm |
| QKV proj | merged qkv GEMM | merged qkv | merged qkv | 3 matmuls | 3 mul_mv | w12 GEMV qkv | GEMM qkv |
| q/k norm | split+q_norm+k_norm (Inductor) | fused with RoPE | fused with RoPE | 2 rms_norm | 2 rms_norm+mul | **qknorm+RoPE+KV write (1 kernel)** | same |
| RoPE | rotary_embedding (opt. fused w/ norm, off) | table_qk_norm_rope (prefill opt-in) | fused_qk_norm_rope | 2 rope | 2 rope | ↑ | ↑ |
| KV write | reshape_and_cache_flash | in attention backend (or fused in RoPE) | attention preprocessing kernel; MMHA in-kernel | 2 slice copies | 2 set_rows | ↑ | ↑ |
| attention | FA / FlashInfer (split-KV decode) | FlashInfer / FA3 | FMHA / XQA / MMHA multi-block | sdpa_vector (2-pass) | flash_attn_ext_vec + reduce | split-K decode + combine | flash (simdgroup / tensor-op) |
| O proj | GEMM | GEMM | GEMM | matmul + add | mul_mv (+add fused in few-row MMA) | **GEMV + residual** | **GEMM + residual** |
| post-attn norm | fused_add_rms_norm | fused_add_rmsnorm | fused add+norm | rms_norm | rms_norm+mul | rmsnorm | rmsnorm |
| gate/up | merged gate_up GEMM | merged | merged (FP8: +SwiGLU fused, ~1 %) | 2 matmuls | 2 mul_mv | **w12 GEMV gate\|up + SwiGLU** | **GEMM + SwiGLU epilogue** |
| act | SiluAndMul | silu_and_mul | silu_and_mul | compiled swiglu | glu | ↑ | ↑ |
| down | GEMM (residual in next fused_add_rms_norm) | same | same | matmul + add | mul_mv + add | **GEMV + residual** | **GEMM + residual** |
| **kernels / layer** | ~10-11 | ~9-10 | ~8-9 (decode: fewer with MMHA) | ~17 | ~15-17 | **9** | **8** |

Fusions others have that we don't:
1. **Attention + KV write + RoPE in one decode kernel** (TRT-LLM MMHA). We do qknorm + RoPE + KV write in one kernel
   but keep it separate from attention. Bound measured ≤ 1.5 % (I2.4).
2. **Residual add fused into the *next* norm** (vLLM / SGLang / TRT fused_add_rmsnorm). We put the residual into
   the GEMV / GEMM epilogue instead, which saves the same bytes. The norm stays separate on purpose (I2.11 / I3.7
   measured no gain from fusing it).
3. Everything else they fuse, we fuse too, or we fuse more. Nobody in production fuses gate|up + down (only
   research megakernels do), and nobody fuses RoPE / KV write into the prefill GEMM epilogue. vLLM and SGLang
   deliberately keep prefill unfused: compute-bound, threshold <= 256 tokens, and the prefill variant is opt-in only.

---

## 3. KV-cache layouts and tricks for single-stream long-context decode

| technique | who | applies to single-stream Apple? |
|---|---|---|
| Paged / blocked KV (block table) | vLLM, SGLang, TRT-LLM, FlashInfer | Not for speed: FlashInfer measures page size 1 within 1 % of dense for decode, so it is *cheap* but buys nothing for one stream. Possible use: **memory growth on the iPhone** (ours is preallocated: 28 x 2 x C x 1024 x 2 B = 1.8 GB at C = 15600 **(inference)**). MLX grows in 256-token steps instead. |
| Head-major (HND) vs token-major (NHD) | MLX, TRT-LLM contiguous: head-major; vLLM, FlashInfer default, llama.cpp: token-major | FlashInfer: no significant difference for fp16, HND better for fp8. Ours streams 256 B per key per kv head with a 2 KB stride. **(inference)** Expect ≤ a few % on attention; matters mainly if KV goes 8-bit (128 B rows per head + scales). |
| Split-K / Flash-Decoding (+ combine) | everyone (TRT multi-block, FlashInfer split-KV, MLX 2-pass, llama.cpp nwg = 32) | Already ours. Split count is tuned per device class elsewhere: MLX 32-1024 blocks by chip class and key count; llama.cpp per-family table. Ours: ceil(n / 128) capped at 16, tuned. |
| GQA head-group sharing in decode | FlashInfer, MLX 2pass (gqa_factor simdgroups per TG), `_gqa` HPT variant, TRT XQA | Already ours (g2: both q heads of a kv head per threadgroup). |
| K/V staged in threadgroup memory vs straight to registers | MLX: registers; llama.cpp: Q in TG, K/V from device; #3837 TG-staged kernel 1.5x faster on M1 | **Open for M2** (pre-dynamic-caching). Ours loads 8-B half4 straight to registers, 4 keys in flight. |
| Load unrolling / V prefetch / 16-B vector loads | PyTorch INT4 blog (+7 % each), MLX TK = 4 prefetch | Partly tried: 8 keys in flight was +3 % slower. 16-B loads (16 lanes per key, 2 keys per step) not tried (P14 #2). |
| Low-precision KV (INT8 / FP8, fused dequant) | TRT-LLM INT8 / FP8, vLLM fp8, llama.cpp q8_0 / q4, MLX 8-bit g64 | **Biggest lever left at long C**: halves 40 % of the C = 15600 step. Lossy, so it needs a user precision decision. The INT4 blog warns that a naive fused-dequant kernel can eat the whole gain. |
| Unified max / no rescale (FlashDecoding++) | FD++ | Small: we are memory-bound at long C. Rescale cost is ALU. |
| KV in SLC / prefetching next weights | Hazy megakernel | Tried (stream next GEMV weights into SLC): +0.6 to +3.2 % slower. Closed. |

---

## 4. Whole-MLP fusion (gate|up + SwiGLU + down)

- **Dual-GEMM (gate|up + SwiGLU)** is standard and gives small gains: llama.cpp CUDA GEMV fusion 1.02-1.08x tg;
  TRT-LLM `gemm_swiglu` ~1 %. We already have it in both GEMV and GEMM.
- **Whole MLP in one kernel**, from the evidence:
  - Decode: only research megakernels do it (Hazy, Mirage-style). Their gain comes from launch / tail / prefetch
    bubbles; activation traffic is negligible. On the Mac, dispatch removal measured 0 % and SLC prefetch was
    slower, so expect ~0 there **(inference from our measurements)**.
  - Prefill: the intermediate (BM x 6144 f16 = 384 KB for BM = 32) does not fit the 32 KB threadgroup memory, and
    Apple has no DSM / clusters. FlashFuser shows fusion "fails" exactly then. Alternatives: an f32-atomic split of
    the down GEMM over intermediate chunks (48 x more output traffic), or recomputation. Neither pays
    **(inference)**.
- Verdict: don't build the whole-MLP kernel for prefill. For decode, only consider it on the iPhone if the
  inter-dispatch gaps there turn out large (experiment 6).

---

## 5. Ranked experiments for lokinfer

Effects are estimates. "Bound" means the time of what would be removed.

### 1. 8-bit KV cache with fused dequant (decode attention + prefill flash K/V loads) — needs a user precision decision first
- What: K/V stored as int8 with a per-(token, kv head) f16 scale, or fp8-e4m3 emulated (Apple GPUs have no fp8
  ALU, but dequant is a cheap convert). Written by `qknorm_rope_kv`. Decode: 16-B loads of 16 int8 per lane.
- Expected:
  - Mac: decode C = 15600 attention 6.19 → ~3.3 ms, so **−18 to −19 % per step**; ~0 at C = 480.
  - iPhone: similar share at long C **(inference)**.
  - KV memory halves (1.8 → 0.9 GB at C = 15600), which matters most on the iPhone.
  - Prefill flash: small (compute-bound).
- Effort: medium-high: write path, the decode kernel on both devices, prefill flash on both paths, and tolerance
  tests on transcripts.
- Evidence: TRT-LLM / vLLM / llama.cpp / MLX all ship 8-bit KV. MLX #3789 reports +8-12 % decode on 7B (unreviewed).
- Risk: the INT4 blog shows a naive dequant kernel can deliver 0 % (vector loads, unrolling and prefetch were
  required). Consider an HND sub-layout so each kv head's 128-B rows plus scales stay contiguous.
- Search online first: llama.cpp `fa_vec_q8_0.metal` + `dequantize.h` (q8_0 in the vec FA loop); MLX
  `QuantizedKVCache` + `quantized_scaled_dot_product_attention` status; TRT-LLM INT8 / FP8 KV scale handling
  (per-tensor vs per-head); KIVI (per-channel K / per-token V) and KVQuant papers for 8-bit accuracy on ASR-like
  long contexts; the PyTorch INT4 decoding blog's optimization list.

### 2. Decode attention bandwidth: threadgroup-staged K/V + 16-B loads + per-device tuning
- What: a variant of `lk_f16o_attn_decode` where each threadgroup cooperatively loads 32-64-key K/V tiles with 16-B
  loads into double-buffered threadgroup memory (issue tile i+1 before computing tile i), the simdgroups consume
  from TG. Plus the 16-lanes-per-key / 8-dims-per-lane register variant from P14 #2. Autotune
  (keys-per-split × staging × NE) per device, as llama.cpp's per-family table does.
- Expected:
  - Mac: 289 → ~320 GB/s (94 % of the measured 341), **−0.3 to −0.8 ms at C = 15600 (−2 to −5 %)**.
  - iPhone: smaller. A20-class has dynamic caching, where #3837 found register variants fine **(inference)**.
- Effort: low-medium (one kernel + tune rule).
- Evidence: #3837 (TG-staged split-S 1.52x over MLX's register kernel on M1; load-only 475 GB/s; M1 / M2 register
  pressure); PyTorch INT4 blog (+7 % each from load unrolling and V prefetch); llama.cpp keeps Q in TG and tunes
  NE / Q per family. Our "8 keys in flight +3 %" result argues against simply deepening register prefetch.
- Search online first: MLX `sdpa_vector.h` (`2pass_1`, `_gqa` HPT), llama.cpp `fa_vec_common.metal` +
  `ggml-metal-tuning.cpp` (Apple8 rows) + discussion #27668 / PR #27824 (tuner), MLX issue #3837 thread (kernel
  source offered by the reporter), Apple "Optimize Metal Performance for Apple silicon" on threadgroup memory vs
  device loads on M1 / M2.

### 3. Decode: fold q/k-norm + RoPE + KV write into the decode attention kernel (TRT-LLM MMHA style)
- What: for T = 1, every split threadgroup normalizes and rotates its q heads (128 dims, trivial). The split that
  owns `pos` also normalizes and rotates k, writes the K/V row, and uses it directly. This removes the
  `qknorm_rope_kv` dispatch and its 8 KB write + read per layer.
- Expected:
  - Mac: ≤ the measured bound of 0.06-0.2 ms per step (0.4-1.5 %), and likely ~0 given the 0 % dispatch results.
  - iPhone: unknown, test there first **(inference)**.
- Effort: low-medium.
- Evidence: TRT-LLM MMHA does exactly this (source). vLLM QK-norm + RoPE + KV write (ROCm) 2-4 % E2E only at
  ≤ 256 tokens. llama.cpp CUDA rope + set_rows ~1 %. Server-GPU gains include launch overhead we don't pay on the Mac.
- Search online first: TRT-LLM `decoderMaskedMultiheadAttentionTemplate.h` (the `apply_rotary_embedding` +
  "Write the K values to the global memory cache" block), vLLM `qk_norm_rope_kvcache_fusion.py` + AITER
  `fused_qk_norm_rope_cache_pts_quant_shuffle`, llama.cpp PR #16884 / #16977.

### 4. Reference benchmark: llama.cpp Metal FA (vec + tensor) and MLX SDPA on our exact shapes, both devices
- What: run llama.cpp `test-backend-ops perf -o FLASH_ATTN_EXT` (hd 128, 16 q / 8 kv heads, KV 480 / 4096 / 15600,
  f16 and q8_0 KV) and MLX `mx.fast.scaled_dot_product_attention` at the same shapes. This gives the external
  reference ceiling the guide asks for, and decides whether 2 and 1 have headroom. The tensor-op FA kernel is the
  reference for the iPhone prefill kernel.
- Expected: no direct gain; it decides 1 / 2 and the iPhone prefill-attention priority.
- Effort: low (CLI only, no GUI).
- Search online first: llama.cpp `tests/test-backend-ops.cpp` FA cases, llama.cpp `fa_tensor.metal` (Metal 4
  `matmul2d` FA), MLX `benchmarks/python/sdpa_vector_bench.py`, WWDC26 session 330 (cooperative-tensor reuse
  of S as P·V's left input).

### 5. KV layout microbench: token-major vs head-major / per-kv-head blocks (pair with 1)
- What: a standalone read-only bandwidth kernel and the decode kernel on `[K/V][pos][kvh·128]` (ours) vs
  `[K/V][kvh][pos][128]` vs blocks of 64 tokens per kv head (`[block][kvh][64][128]`, which also enables growable
  allocation for the iPhone).
- Expected: f16 0 to −3 % of attention **(inference; FlashInfer saw no difference for fp16)**. Larger if 8-bit KV
  is adopted (HND better for fp8 per FlashInfer). Blocks enable growth instead of max preallocation.
- Effort: low for the microbench; medium to switch the layout (KV-write kernel, prefill flash, decode, the
  reference-comparison tests).
- Search online first: FlashInfer kv_layout tutorial + paper appendix B (page-size results), MLX `cache.py`
  (step = 256 growth), TRT-LLM `mmha_notes.md` (`[B, H, Dh/x, L, x]` K layout), vLLM `reshape_and_cache_flash`
  block layout `[num_blocks, block_size, kv_heads, hd]`.

### 6. iPhone only: measure inter-dispatch gaps in decode before any more decode fusion
- What: GPU timestamps per dispatch on the iPhone decode step (C = 480). Sum of (start of k+1 − end of k).
- Expected: if gaps are > 3 % of the step, revisit experiment 3 plus a chunked gate|up → down (Hazy-style counters)
  fusion for the iPhone only. If not, close decode fusion for good on both devices.
- Effort: low.
- Evidence: Hazy megakernel (gains come from launch / tail bubbles); Mac 0 % measured; no iPhone measurement.
- Search online first: Metal `MTLCounterSampleBuffer` stage-boundary sampling on A-series, MLX / llama.cpp
  reports of iOS dispatch overhead, Hazy "No Bubbles" counters design, Mirage MPK (persistent kernel) paper.

### Not recommended (evidence says close)
- **Prefill RoPE / qk-norm / KV write into the qkv GEMM epilogue, or Q-norm into the flash Q load**: bound 0.3 %
  (audit B + C). vLLM limits rope + KV to ≤ 256 tokens ("prefill compute-bound, use separate kernels"). SGLang's
  prefill qk-norm-rope is opt-in only. vLLM keeps qk-norm-rope off because it is slower on H100.
- **Whole-MLP single kernel for prefill**: the intermediate doesn't fit in threadgroup memory and Apple has no
  DSM (§4).
- **Paged KV for speed**: no single-stream benefit (FlashInfer: within 1 %). Only consider blocks for iPhone
  memory growth (experiment 5).
- **Residual + RMSNorm fusion à la fused_add_rmsnorm**: we already carry the residual in the epilogue. Fusing the
  norm was measured as no gain (I2.11, I3.7).
