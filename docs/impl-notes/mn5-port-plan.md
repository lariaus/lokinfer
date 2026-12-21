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

## Ops list (MN5.3) and what lokinfer already has

Per decoded token (prefill: the same ops as GEMMs / chunked forms). "Reuse" = an in-tree kernel family at other
shapes; "adapt" = an in-tree kernel whose math is close; "new" = written for this model.

| # | op | shapes (decode) | count / token | lokinfer starting point |
|---|---|---|---|---|
| 1 | token embedding row, Q8_0 | 3072 | 1 | reuse `lk_q80_embedding` |
| 2 | wide-residual read: sum of 3 streams x r, RMSNorm x w | 3 x 3072 | 40 + 40 + 28 + 1 | new (tiny; fuse with 3) |
| 3 | wide-residual write: 3x3 mix + w x update | 3 x 3072 | 76 | new (fuse with the next read) |
| 4 | GDP input projections q / k / v / gate / alpha / beta, Q8_0 | 3072 -> 18528 (one fused GEMV) | 32 | reuse `lk_q80_gemv*` (concatenated rows) |
| 5 | causal conv k=4 + SiLU (+ conv state) | 16896 ch | 32 | adapt `lk_q38_gdn_conv` |
| 6 | L2 norm q / k, softplus decay, sigmoid beta, 3 Householder steps, o = S q / sqrt(128) | 24 heads, S 64 x 128 f32 | 32 | adapt `lk_q38_gdn_rec` (one step -> 3 steps; dv 64) |
| 7 | gated RMSNorm per 64-wide head x ssm_norm | 1536 | 32 | adapt `lk_q38_gated_norm` (64-wide groups) |
| 8 | GDP output projection, Q8_0 | 1536 -> 3072 | 32 | reuse `lk_q80_gemv*` |
| 9 | DSA q / k / v (+ indexer k, q_b, proj), Q8_0 + BF16 | 3072 -> 4096 + 256 + 256 (+ 128 + 512 + 4) | 8 | reuse Q8_0 GEMV; indexer LayerNorms new |
| 10 | MQA decode attention, 16 heads x 256, 1 KV head, no RoPE | C keys | 8 | adapt the Gemma 4 head-dim-256 attention (group 16) |
| 11 | lightning indexer scores + top-2048 + sparse attention (C > 2048 only) | 4 x 128 over C keys | 8 | new |
| 12 | router: F32 GEMV 3072 -> 512, sigmoid, + bias, top-10, normalize x 3.16 | 512 | 28 | adapt `lk_moe_router*` / `lk_moe_topk` |
| 13 | latent down, Q8_0 | 3072 -> 768 | 28 | reuse Q8_0 GEMV |
| 14 | 10 experts: MXFP4 up 768 -> 4096, clamped relu^2, MXFP4 down 4096 -> 768, weighted sum | 10 x 2 x 3.1 M weights | 28 | adapt the Gemma 4 MoE expert GEMVs + `lk_mx4_*` decode (E2M1 x E8M0) |
| 15 | RMSNorm(768), latent up Q8_0 768 -> 3072 | | 28 | reuse |
| 16 | shared expert, Q8_0 3072 -> 4096 -> 3072, clamped relu^2 | | 28 | reuse Q8_0 GEMV + new activation |
| 17 | dense FFN, Q8_0 3072 -> 12288 -> 3072, clamped relu^2 | | 4 | reuse |
| 18 | head: wide read + RMSNorm, LM head Q8_0 3072 -> 262144 (f32 logits) | | 1 | reuse `lk_q80_gemv_ks_8x1_f32` |

Bytes read per decoded token with every weight resident: trunk ~5.3 GB Q8_0 is mostly NOT touched per token (the LM
head 0.86 GB and the embedding row are; projections 32 x 60 MB + 8 x 17 MB + shared/latent 28 x 31 MB + dense
4 x 80 MB ~ 3.4 GB) + experts 28 x 10 x 3.34 MB = 0.94 GB -> ~5.2 GB / token -> ~75 tok/s at 400 GB/s if all were in
RAM; out of core the expert misses dominate.

Expert storage decision: the experts are repacked ONCE (lossless, the same E2M1 nibbles and E8M0 exponents) into a
lokinfer expert file: one page-aligned 3.34 MB slot per (layer, expert) holding up + down in the kernel's planar
layout, so a miss is ONE aligned pread straight into a cache slot of a shared Metal buffer (the GGUF needs 2
unaligned reads per expert and an interleaved block layout). The trunk is folded like the earlier ports (planar Q8_0).

## MN5.3 research conclusions (docs/impl-notes/mn5-ops-research.md)

- The routed MoE input is read from the PRE-mixer streams, so each MoE block's top-10 experts are known before its
  mixer runs: the expert reads of block l overlap block l's GDP / DSA mixer + shared expert (router first, in its own
  command buffer; host reads the ids, preads the misses on 8-16 threads into the slot buffer; the expert kernels wait
  on a shared event). oMLX's overlap of reads with attention: 23 -> 33.5 tok/s (M5 Pro, reported).
- `hc_*_mix` is diagonal in this checkpoint (the converter builds diag(retention)): the write is x_s <- a_s x_s + w_s u.
  The kernels take the diagonal (checked at fold time; a non-diagonal file is refused).
- GDP decode: one fused kernel (conv 4 + SiLU, L2 norms, gates, 3 Householder steps, gated RMSNorm), state in
  registers, 8 lanes per value row, no padding of v to 128 (llama.cpp pads, doubling the state work). Prefill: per-token
  rank-3 recurrent first (chunked lost end to end on pre-M5 chips in the oMLX measurements); chunked = an experiment.
- DSA: no indexer up to 2048 keys; above, gather the selected keys in decode (no -inf mask); radix-select top-k.
- MXFP4 decode: bit tricks, no lookup table (lokinfer's lk_mx4_raw8 already does this); decode MoE = 2 kernels (up +
  clamped relu^2; down with router weights + sum over the 10 experts + RMSNorm(768)).
- Wide residual: one kernel per write point producing the next normed reads (attention and MoE shortcut) in one pass.
- SSD: ~5.3-5.8 GB/s sequential on M2 Max (reported); pread from a thread pool beats mmap by far (9.3 vs 0.23 GB/s,
  oMLX); random 1.7-3.3 MB read throughput must be measured (MN5.7). Frequency-decayed eviction beat LRU by 5-7 %
  fewer misses (oMLX); next-layer prediction made decode slower there.

## Step list

See docs/todo.md, section MN5 (MN5.0 - MN5.21), mirrored on the dashboard.

## MN5.7 expert streaming: measurements and design (2026-12-20)

SSD (M2 Max internal, `bench/models/mn5_ssd_bench.py`: experts.bin, F_NOCACHE + read-ahead off, random never-read slots):

| read | threads 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| whole slot 3.34 MB, GB/s | 4.66 | 6.66 | 6.62 | 6.57 | 6.63 |
| whole slot, batch of 50, ms | 36.2 | 25.7 | 25.7 | 25.5 | 25.5 |
| half slot 1.67 MB, GB/s | 3.81 | 5.82 | 6.67 | 6.49 | 6.48 |

The device saturates at ~6.6 GB/s with 2-4 readers; more threads buy nothing (and an Apple-silicon expert-streaming
engine reports that extra I/O parallelism competes with the GPU for the memory controller), so the reader pool is 4
threads reading whole slots.

Cache (`bench/models/mn5_cache_sim.py`, replaying the goldens' routing traces; prompt rows warm the cache, decode rows
counted):

| cache | slots | LRU hit rate (short / medium / long) | misses per decode token |
|---|---|---|---|
| 4 GB | 1196 | 0.57 / 0.65 / 0.62 | 99-121 |
| 8 GB | 2393 | 0.73 / 0.74 / 0.75 | 70-76 |
| 12 GB | 3590 | 0.83 / 0.80 / 0.81 | 47-56 |

A frequency-decayed score is no better than LRU on these traces (worse at small sizes after a long prompt). Decode I/O
floor at 12 GB: ~54 misses x 3.34 MB = 180 MB = ~27 ms per token at 6.6 GB/s, so streaming dominates decode unless the
reads overlap compute. Design for MN5.10:
- LRU slot pool in one GPU buffer (12 GB on the 32 GB Mac: trunk 5.5 GB + pool 12 GB + KV / states leaves headroom).
- 4 reader threads, whole-slot preads into the pool, issued as soon as the router of a block has run; the block's GPU
  work for the mixer (which does not need the experts) runs while the reads land.
- Prefetch the next block's experts from the current hidden state's router only if a later measurement shows a high hit
  rate for the guess (MN5.10 experiment; deferred until the overlap is in).

## L3.7 layer-major prefill (design, 2026-12-21)

Measured (quick E2E run, 14:02-14:08): a 1024-row prefill chunk routes to ~all 512 experts of each of the 28 MoE blocks,
so every chunk re-reads ~48 GB (~7 s at 6.6 GB/s): TTFT ~ chunks x sweep (prompt-long 2 chunks 16.3 s, chat-short
128 rows 3.8 s). Literature: chunked prefill re-loads experts per chunk (layered prefill, arXiv 2510.08055: +39 %
traffic); layer-by-layer prefill over a double buffer hides the loads behind compute (Tideway, arXiv 2611.14848);
whole-layer expert loads for prefill (arXiv 2609.18063).

Design (models/mn5/model.py, opt path; decode unchanged):
- Mn5.prefill(ids, pos) for T > one chunk: the segments run layer-major. "start" for every chunk (each chunk's streams
  kept: [3, rows, 3072] f32, 302 MB at 8192 rows), then per MoE block i: begin(i, union of every chunk's ids) starts
  the reads; ("mix", i) for every chunk in order (GDP state / DSA KV stay sequential) while the reads land; finish;
  ("ffn", i) for every chunk with the same slot table. Each block's experts are read once per prompt.
- The pool must hold one block's union (<= 512 slots = 1.7 GB) and keep it for every chunk (cache.cur already protects
  the current block). The next block's reads can start as soon as its router ids exist (after its ffn(i - 1) for every
  chunk): they overlap mix(i + 1).
- Prefill experts must not push out the decode-hot set: measure the decode hit rate right after a long prefill; if it
  drops, admit prefill-only experts at the LRU tail (or skip the host level for them).
- Gate: the logits equal chunked prefill's (same kernels, same row order per block), test vs the goldens.
