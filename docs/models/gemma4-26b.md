# Gemma 4 26B-A4B QAT (Q4_0 GGUF, mixture of experts) on lokinfer, Mac GPU

`unsloth/gemma-4-26B-A4B-it-qat-GGUF` / `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (14.2 GB): the text decoder of
Gemma 4 26B-A4B (128 experts, top 8, ~4 B active parameters per token), forward pass on the Mac GPU (M2 Max). Plan,
status and the step-by-step port: `docs/impl-notes/gemma4-26b-port-plan.md`; MoE research source map:
`docs/impl-notes/gemma4-26b-moe-research.md`; every optimization experiment (kept and rejected):
`docs/optimization-diaries/gemma4-26b-q40-mac-gpu.md`; Level 1 kernel scorecard:
`docs/impl-notes/gemma4-26b-mac-l1-scorecard.md`. The text-in / text-out pipeline is in "E2E pipeline" below.

Status (2026-12-19 16:20, optimization closed by the user: "good enough, stop opti"): Level 1 recorded 51 / 51 E2E
cells ahead of MLX; Level 2 recorded 8 / 8 cases ahead of the fastest reference (perf/results.html, table below). The
Level 2 rows were recorded before the 12:55 prefill attention change (ML / KP fragment loads on the G 2 flash kernel,
Level 1 attention cells 0.59-0.77 vs MLX), so they understate the current prefill speed. References: llama.cpp (Metal, flash attention) and MLX
(mlx-lm on an exact Q4_0 -> affine 4-bit conversion). llama.cpp = master 53e4a1a (2026-12-19), prefill the best of
`-ub 512` / `-ub 2048` per case (2048 is ~10 % faster at prefill 2048), each cell the fastest of its recordings.
lokinfer: `bench/models/bench_gemma4.py --model gemma4moe --record`, one process per case after
`scripts/mac_wait_cool.py`.

| Level 2 case (Mac GPU) | lokinfer ms | llama.cpp ms | MLX ms | speedup vs fastest |
|---|---|---|---|---|
| prefill 16 | 37.04 | 53.08 | 66.98 | 1.43x |
| prefill 128 | 150.41 | 168.40 | 233.40 | 1.12x |
| prefill 512 | 466.15 | 502.91 | 648.05 | 1.08x |
| prefill 2048 | 2090.05 | 2420.73 | 2612.51 | 1.16x |
| decode C=128 | 9.12 | 11.29 | 15.29 | 1.24x |
| decode C=1024 | 9.47 | 11.97 | 16.07 | 1.26x |
| decode C=4096 | 10.07 | 12.54 | 16.49 | 1.25x |
| decode C=16384 | 11.09 | 14.65 | 19.60 | 1.32x |

## The model

| | value |
|---|---|
| layers | 30: 5 sliding + 1 global, repeated (global = 5, 11, 17, 23, 29) |
| hidden | 2816; RMSNorm eps 1e-6, gain used as is |
| attention | 16 query heads; sliding: head dim 256, 8 KV heads, window 1024, RoPE 1e4; global: head dim 512, 2 KV heads, k_eq_v (no v_proj), proportional RoPE 1e6 (64 of 256 pairs rotate); QK norms, scale 1 |
| dense MLP | GeGLU 2112 (gate / up / down), next to the experts in every layer |
| MoE block | 128 experts, top 8, expert GeGLU 704: `ffn_gate_up_exps` [128, 1408, 2816] (gate rows 0-703, up 704-1407), `ffn_down_exps` [128, 2816, 704] |
| router | `softmax(W_r (rms(h) * 31.25 / sqrt(2816)))` in f32 on the residual h (not the normed one), top 8, renormalized, times a per-expert scale (`ffn_down_exps.scale`, 0.98-1.02) |
| embedding / head | 262144 x 2816 Q4_0, tied, `embed[t] * sqrt(2816)`; logits 30 tanh(z / 30) |
| file | every matrix Q4_0 (experts 12.8 GB of 14.2 GB), f32 norms / router |

Layer:

    h += post_attn_norm(attn(attn_norm(h)))
    m1 = post_ffw_norm_1(mlp(ffn_norm(h)))
    w, idx = router(h)
    m2 = post_ffw_norm_2(sum_k w_k expert_{idx_k}(pre_ffw_norm_2(h)))
    h = (h + post_ffw_norm(m1 + m2)) * layer_output_scale

Router near-ties: two experts' logits can be within float rounding; the model test allows the documented tie rules
(`tests/models/test_gemma4_26b.py`, goldens record the true router gap per row).

## Files

- `models/gemma4moe/reference_gguf.py`: the PyTorch reference over the GGUF (dequantized on the fly).
- `models/gemma4moe/goldens.py`: short / medium / long goldens (greedy tokens, teacher-forced logits, router gaps).
- `models/gemma4moe/model.py`: the fold (`load_weights`: memory-mapped planar Q4_0 `.npy`, built once), the `basic`
  graph (one op per reference step: the correctness baseline) and the `opt` graph (a general graph + a T = 1 decode
  graph, picked per call by `_OptGen`), `kv_cache`, `forward_logits`, `greedy`. Prompts run in 1024-row chunks.
- `models/gemma4moe/runtime_options.json`: tuned settings for mac-gpu.
- Kernels: `kernels/gpu/gemma4moe_basic.metal` + `gemma4moe_gpu.cpp` (router, top k, expert GEMVs, routing map,
  few-row grouped kernels, decode fusions, norms), `kernels/gpu/f16_fused.metal` (`lk_moe_grouped_q40`, the tiled
  grouped expert GEMMs on the shared `lkm` MMA core, and the dense Q4_0 family shared with the 31B port),
  `kernels/gpu/gemma4_basic.metal` + `gemma4_gpu.cpp` (attention, shared with the 31B port).

## Using it

```python
from models.gemma4moe import model as M
sd = M.load_weights()
gen = M.build_generate(sd, "opt", options=M.runtime_options("mac-gpu"))
kv = M.kv_cache(4096, "opt")
toks = M.greedy(gen, ids, 64, kv)
```

One big-model job at a time (`scripts/lk-lock /tmp/lokinfer-bigmodel.lock`); the weights are memory-mapped and
uploaded once.

## E2E pipeline (text in, text out; G26E, 2026-12-19)

```
.venv/bin/python -m models.gemma4moe.export_text       # ~/.cache/lokinfer/models/gemma-4-26b-a4b-it-qat-q4_0 (~10 MB)
build/lokinfer-decode -m gemma-4-26b-a4b-it-qat-q4_0 -p "Explain how a bicycle stays upright." --think off
build/lokinfer-chat -m gemma-4-26b-a4b-it-qat-q4_0 --think on
```

- Same pipeline as the 31B (docs/models/gemma4.md "E2E pipeline"): the tokenizer, template, reasoning markers, stop ids
  and generation_config are the 31B's files byte for byte (pinned by a test). KV: 25 sliding layers in a 2048-row ring
  + 5 global layers over the context.
- Graphs: prefill = the general opt graph, prefill_kv = the same without the head, decode = the T = 1 graph (dense MLP
  fused into the experts' grids) with token in / token out. Weights referenced in the fold (no copy).
- Tests: `tests/models/test_gemma4_26b_e2e.py` (slow, ~35 s): short / medium greedy identical; long first differs at
  17, where lokinfer gives the f64 argmax and the golden (torch f16's greedy run) does not; KL at the torch f16 level
  (short 8.8e-5 vs 9.8e-5, long 9.4e-4 vs 1.5e-3); the near-tie rule also counts router near-ties.
- Speed: first run TTFT 90 ms (23 tokens), decode 116 tok/s (TPOT 8.6 ms). Recorded (perf/e2e.html, 2026-12-19, 2
  rounds): #1 on 6 / 6 scenarios vs llama.cpp b13039 on the same GGUF (TTFT 0.67-0.89x, TPOT 0.69-0.73x).

## The opt forward pass

Per layer, attention as in the 31B port (`gemm_q40_opt` on `[q ; k ; v]`, `qkv_norm_rope_kv_g4` /
`attention_qkv_g4_dec`, `gemm_q40_opt` on o). Then:

- Prefill (T > 1): `postnorm_add_rms_g4` (residual + the dense MLP's norm), dense `gemm_geglu_q40_opt` + `gemm_q40_opt`,
  `moe_router_opt_g4` (norm + f32 logits + top 8 + softmax in two dispatches), `rmsnorm_g4` (the experts' norm),
  `moe_experts_q40`, `moe_postnorm3_add_rms_g4` (both MLP post-norms, their sum, the post-FFN norm, residual, layer
  scalar and the next layer's input norm in one dispatch).
- Decode (T = 1, `model.dec_graph 1`): `moe_postnorm_add_rms2_g4` writes both MLP inputs, the router, then
  `moe_dense_gateup_geglu_q40` (the dense gate_up rides in the experts' gate_up grid) and
  `moe_dense_down_combine_q40` (the dense down in the experts' down + weighted-combine grid), `moe_postnorm3`:
  9 dispatches per layer instead of 12.

`moe_experts_q40` by token count T:
- T < 40 (`moe.grouped_min_t`): expert GEMVs. Gate_up + GeGLU: one simdgroup per 2 output pairs, lanes take whole
  32-value blocks; down + combine: the k experts' blocks flattened over the lanes, the routing weight folded into the
  block scale. Q4_0 decode = the **subnormal block decode** (`moe.gemv_hx`): one AND turns a uint of 8 nibbles into
  two exact f16 subnormals (q 2^-24 / 16 q 2^-24), two fma chains on the unscaled x, the zero point as the chain's
  start (-8 sum(x) 2^-24), 2^20 once after the reduction.
- T >= 40: `lk_moe_map` (one threadgroup: per-expert counts, prefix sum, rows sorted by expert, one (expert, first
  row, rows) descriptor per 16-row tile that never straddles experts), then the tiled grouped GEMMs (BM 16 x 64
  columns, 2 x 2 simdgroups, Q4_0 B tiles decoded exactly into threadgroup memory, GeGLU paired in the gate_up
  epilogue, gathered A rows), then `lk_moe_wsum`. Row fragments past a tile's real rows skip their loads and MMAs
  (`lkm::BlockMMA::mma_rows`); full fragments keep the hinted loop.
- Few-row grouped kernels (`lk_moe_fr_q40`, weights straight into MMA registers): built and kept as an option
  (`moe.fr_min_t`), tied or lost to the tiled kernels with row skipping.

## Correctness

- `tests/kernels/test_gemma4moe_gpu.py`: router (incl. ties), expert GEMM / GEMV (both decodes, every NR), wsum,
  the routing map + tiled / few-row grouped paths (several BM / NT / NSG configs, multi-tile experts, k = E), the
  decode fusions (expert halves bit-identical to the unfused ops), the fused norms (bit-identical).
- `tests/models/test_gemma4_26b.py --run-slow`: basic and opt graphs vs the goldens (greedy tokens + logit bounds).

## Measuring this model

- Kernels: `MODEL=gemma4moe bench/external/ab_gpu_time.py <case> <rows>` (cases moe, qkv, qkg, oq, og, mlp, head,
  g4asq / g4agq / g4as / g4ag): both engines in one process, GPU time.
- Per-kernel profile of one forward call: the opt graph under the lokinfer profiler (diary: "GPU sum"); counters:
  `prof-lokinfer counters "moe_experts g4moe M=128"` (bench/kernels/bench_f16_fused_gpu.py).
- Compare variants in one process with alternated arms: long prefills (1024+ rows) run under the power limiter and
  single profile snapshots of the same arm varied 690-1022 ms; sustained decode is clock / issue-bound, so dispatch
  savings that lower the GPU sum can tie in sustained wall time.

## Where the time goes and what is left

- Prefill 128 / 512: experts ~82 / ~235 ms of the 30 layers, dense Q4_0 GEMMs ~57 / ~200 ms. The grouped expert GEMMs
  are ALU-bound (counters: ALU limiter 86-93 %, F32 68-78 %) at ~55 % of the ~10.8 TFLOPS matrix peak (dense ~79 %):
  padding of partial 8-row fragments and the per-16-row weight decode. Tried and rejected (diary): bigger tiles
  (BM 32 / 64), interleaved accumulators in the few-row kernel, half x fragments, split-K / tile options on the dense
  GEMMs.
- Thinnest Level 1 margins when the work stopped: o + norm + next q at 512 rows (0.989 vs MLX) and 128 rows (0.977),
  global prefill attention 1024@1024 (0.943); llama.cpp was never raced kernel by kernel (Level 1 is vs MLX).
- Decode: expert GEMVs ~3.6 ms for ~1.1 GB per token (~84 % of the measured DRAM peak), attention projections
  ~2.1 ms, head ~1.05 ms (at peak).
