# Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B) MXFP4 port, Mac GPU: plan (MN5)

Status: plan written 2026-12-20 (MN5.0). This plan is expected to change as the work goes on; the step list lives in
docs/todo.md (MN5 section) and on the dashboard (perf/todo.json).

## Goal and fixed choices

- Goal (user): port the model following the how-to-port-transformer-model doc, "optimize the hell out of this model and
  completely explode the fastest reference frameworks, and surpass yourself".
- Model file (chosen with the user): `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`,
  `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, 53,382,640,032 bytes. The MTP draft head
  (`mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, 3.53 GB) is optional, for later speculative decoding.
- Target machine: Mac M2 Max, 32 GB. The model does not fit in RAM, so the routed experts are streamed from the SSD into
  a RAM expert cache (docs/impl-notes/moe-expert-offloading-survey.md). Lossless: no expert pruning, no lower-bit
  re-quantization, no skipped experts by default.
- Correctness (user): golden data is generated once, by running the model piece by piece (one block's weights at a time,
  all prompts through it, saved, freed). llama.cpp on the same GGUF is a second, independent check.
- Perf references per level (user-approved):
  - L1 kernels: MLX ops (mxfp4 `gather_qmm`, `quantized_matmul`, ...) and llama.cpp `test-backend-ops` perf mode.
  - L2 forward pass: a layer-truncated GGUF that fits in RAM, run by lokinfer and llama.cpp (MLX only if the mlx-lm
    model code can run it).
  - L3 E2E: the full model out of core vs llama.cpp with its MoE cache: same file, same machine, same cache budget.
    MLX cannot stream experts, so it would swap: not a comparable L3 reference.

## What the file actually contains (header parse, 2026-12-20)

GGUF v3, architecture `nemochonk`, 1048 tensors, data offset 19,266,304, default 32-byte alignment.

- 40 blocks. The checkpoint's 72 "layers" are sublayers of the pattern
  `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`; each mixer (`M` = Gated DeltaProduct
  linear attention, `*` = DSA sparse MQA attention) plus its optional FFN (`-` dense, `E` MoE) forms one block.
  - 4 blocks `M` + dense FFN (0, 1, 38, 39), 146 MB each.
  - 8 blocks `M` only (2, 6, 11, 16, 21, 26, 31, 35), 66 MB each.
  - 8 blocks `*` + MoE (3, 7, 12, 17, 22, 27, 32, 36), 1.78 GB each.
  - 20 blocks `M` + MoE (the rest), 1.82 GB each.
- Types: experts MXFP4 (bit-exact repack of the official MXFP4 weights); every other projection Q8_0 (re-quantized by
  llama-quantize from the official BF16 weights: lossy vs the official checkpoint, identical for every engine that reads
  this file); `token_embd` and `output` Q8_0 [3072 x 262144]; norms, router, decay, conv, hyper-connection read/write
  F32; `hc_*_mix` and `indexer.proj` BF16.
- Bytes: experts 47.92 GB (89.8 %), everything else 5.45 GB (resident).
- One expert per layer = up 1,671,168 B (4096 rows x 408 B) + down 1,671,168 B (768 rows x 2176 B); the expert index is
  the slowest dimension, so one expert is one contiguous range per tensor (2 preads). Tensor starts are only 32-byte
  aligned (e.g. 3104 mod 4096), so page-aligned / direct I/O must round ranges out.
- Tokenizer: `gpt2` BPE, pre `tekken-num3`, 262,144 tokens, 532,391 merges, control tokens 0-999 (`[INST]`, `[THINK]`,
  `[MODEL_SETTINGS]`, `[TOOL_CALLS]`, ...), bos 1, eos 2, add_bos. Chat template (4,959 chars): system prompt,
  `[MODEL_SETTINGS]{"reasoning_effort": low|high|max}`, `[INST]...[/INST]`, assistant `[THINK]...[/THINK]` + content.

## Forward pass (text only)

Agreed by the official vLLM implementation, llama.cpp `src/models/nemochonk.cpp` (PR #35028), mlx-lm PR #2203 and the
transformers draft PR.

- Wide residual, 3 streams, all initialized to the token embedding. Read: `RMSNorm(sum_s read[s] * x_s)`. Write:
  `x_s <- mix[s] * x_s + write[s] * update` (GGUF stores read = sigmoid(logit), write = 2 sigmoid(logit),
  mix = diag(retention)).
- Block: `a = attn_norm(read_attn)`; MoE blocks also `sc = pre_exp_norm(read_moe)` from the same pre-mixer streams;
  mixer writes; then `f = ffn_norm(read_ffn)`; dense FFN(f), or SharedExpert(f) + RoutedLatentMoE(sc); FFN writes.
- GDP mixer: 24 heads, dk 128, dv 64, 3 Householder steps; projections q 3072, k 9216, v 4608, gate 1536, alpha 24,
  beta 72; causal depthwise conv k=4 + SiLU over [q|k|v] (16896 ch); `g = ssm_a * softplus(alpha + dt_bias)`;
  `beta = sigmoid`; L2-normalised q, k; per token `S <- exp(g) S`, then 3 x `S <- S + beta_r (v_r - S k_r) k_r^T`,
  `o = 128^-0.5 S q`; `y = RMSNorm_group64(o * silu(gate)) * ssm_norm`; `attn_output`. State per layer fp32 24x64x128.
- DSA mixer: 16 query heads x 256, 1 KV head, no RoPE, scale 256^-0.5. Indexer: 4 heads x 128, LayerNorm (weight+bias)
  on q input and on k; score `sum_h w_h relu(q_h . k_s)`; top-2048 keys. Up to 2048 tokens of context this is exactly
  dense causal MQA.
- MoE: router fp32 `sigmoid(sc @ W^T)`, selection on `sigmoid + bias`, weights = sigmoid / sum(top-10) x 3.16. Routed:
  `z = latent_down(sc)` (768), `sum_k w_k down_k(relu(16 tanh(up_k z / 16))^2)`, RMSNorm(768), `latent_up` (3072).
  Shared expert and dense FFN: same clamped squared ReLU, no gate projection.
- Output: `output_norm(sum_s hc_head_read[s] x_s)`, logits fp32 over 262,144.

## Decode cost model (estimates, to be replaced by measurements)

- Resident: 5.45 GB weights + GDP state (32 x 0.79 MB) + DSA KV (528 B/token/layer fp8 in vLLM; we keep f16 first).
- Cold experts per token: 28 MoE layers x 10 x 3.34 MB = 0.94 GB. Expert cache budget ~16-18 GB = ~35 % of all
  experts. Real hit rates must be measured (routing traces from the golden prompts).
- Compute per decoded token: ~7 B active params, mostly 4-bit experts + 8-bit trunk, ~4.5 GB read per token if
  everything were resident: the M2 Max (~400 GB/s) bound is ~90 tok/s in RAM; out of core the SSD (~5-7 GB/s) dominates.

## Correctness plan

1. PyTorch reference of the exact GGUF model (`models/mn5/reference_gguf.py`): reads tensors straight from the local GGUF
   (mmap, one block at a time), dequantizes Q8_0 / MXFP4 in PyTorch, runs every prompt through the block on the CPU in
   f32, saves the block's output streams, frees the weights. This is the "piece by piece" golden run; it needs no extra
   download and matches the weights every engine uses.
2. The math of the reference is checked against the official vLLM code (fork) and llama.cpp's graph, op by op
   (GDP recurrence, indexer top-k, router bias in score space, wide residual).
3. Second check: llama.cpp on the same GGUF (greedy tokens and top logits on the golden prompts), run out of core with
   its MoE cache.
4. Golden check against the official checkpoint (the user's plan): the same piece-by-piece runner over the official
   BF16 + MXFP4 safetensors (ranged downloads of one block at a time, freed after use). It measures what the file's
   Q8_0 trunk costs (greedy agreement, logit error); it is reported, and the GGUF-exact goldens of point 1 stay the
   pass/fail gate, since every engine (llama.cpp included) reads the same Q8_0 weights.

## Expert streaming plan (from the survey, requirements 1-8)

- Resident tier: all non-expert tensors on the GPU (Metal buffers over the mmap'd file regions or copies; never both).
- Cache tier: fixed-size slots (3.34 MB = up + down of one expert of one layer) in one big Metal buffer; LRU / LFU
  eviction; keyed by (layer, expert).
- Backing store: the GGUF itself, read with `pread` on a pool of threads (F_NOCACHE to avoid double-caching in the page
  cache); 2 preads per expert, page-rounded.
- Overlap: router of layer l -> misses issued immediately; shared expert + hits computed while reads land; optional
  prediction of layer l+1 experts from layer l's hidden state.
- Measured first, then tuned: hit rate vs cache size on real traces, SSD throughput with queue depth.

## Reference engines (research 2026-12-20)

- llama.cpp: NemoChonk support merged (PR #35028, 2026-12-17; MTP #35052, recurrent rollback #35206). Reference build:
  master 3b72f5d (Release, Metal). Reported Metal decode 25.4 tok/s in RAM (machine not stated). MoE cache with direct
  I/O: `-cmoe --moe-cache-mib N` (or `--moe-cache-fit`), direct I/O automatic when the experts exceed 1.2x available
  memory (`LLAMA_MOE_CACHE_DIRECT_IO=1` forces it); llama-bench has no MoE-cache flags (use llama-batched-bench or
  llama-server timings). Layer truncation: `llama-quantize --prune-layers` leaves the per-layer arrays at 40 entries,
  so L2 uses a small gguf rewrite (cut block_count, the 3 per-layer arrays, drop blk.N+ tensors).
  L1 shapes: `test-export-graph-ops` then `test-backend-ops perf -b MTL0 --test-file`.
- MLX: mlx-lm PR #2203 open (custom GDP Householder Metal kernel, DSA via argpartition, gather_qmm experts), targets
  converted MXFP4 checkpoints; `mx.gather_qmm(..., mode="mxfp4")` and `mode="mxfp8"` available (MLX 0.32.5).
- Other streaming engines: ds4 (`--ssd-streaming`, own GGUF), oMLX SSD offload (open PR #6717). Neither runs this
  exact file; llama.cpp stays the L3 reference (user-approved), the others are noted as idea sources.

## First measurements (2026-12-20)

- PyTorch reference (models/mn5/reference_gguf.py), float32 CPU, 6-token prompt, all 40 blocks piece by piece: 37 s.
  Top-1 " Paris"; top-10 identical to llama.cpp on the same file, same order, log-prob differences <= 0.06.
- llama.cpp with `-ngl 99 -cmoe` and plain mmap (no MoE cache): prefill 2.3 tok/s, decode 3.2 tok/s, and the Mac swaps
  (27 GB swap used during the run): plain mmap is not a fair L3 setting; L3 uses its MoE cache + direct I/O.

## Step list

See docs/todo.md, section MN5 (MN5.0 - MN5.21), mirrored on the dashboard.
