# Llama 3 Q8_0 (llama.cpp GGUF) on lokinfer

## Supported variants

The exact checkpoints lokinfer supports (model, precision lokinfer computes in, device; GPU only here, other devices in the text below):

- llama-3.1-8b-instruct GGUF Q8_0 on Mac GPU (bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q8_0.gguf)
- llama-3.2-3b-instruct GGUF Q8_0 on iPhone GPU (bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q8_0.gguf)

The Llama 3 port of [llama3.md](llama3.md) on llama.cpp's Q8_0 GGUF files, the format people run in llama.cpp /
Ollama / LM Studio: every matrix (embedding and LM head included) in blocks of 32 weights, one f16 scale `d` + 32
int8 `q` per block (34 bytes, 8.5 bits per weight), `w = d * q`, no offset; norm gains F32. The files are used as
they are (a lossless planar repack at fold time, no re-quantization); "the model" is the exactly dequantized weights.
Built on the MLX 8-bit port ([llama3-8bit.md](llama3-8bit.md)): same graph, same per-row-count kernel dispatch, the
kernels with a Q8_0 variant (`BITS = 80`).

| size | file (HF repo, pinned revision) | target | config |
|---|---|---|---|
| 8B | `Meta-Llama-3.1-8B-Instruct-Q8_0.gguf` (`bartowski/Meta-Llama-3.1-8B-Instruct-GGUF`, `bf5b95e`) | Mac GPU | as the f16 8B (untied Q8_0 head) |
| 3B | `Llama-3.2-3B-Instruct-Q8_0.gguf` (`bartowski/Llama-3.2-3B-Instruct-GGUF`, `5ab33fa`) | iPhone GPU | D 3072, FFN 8192, 28 layers, 24 q / 8 kv heads, head_dim 128, head tied to `token_embd` |

Both files are byte-identical, tensor for tensor, to the Q8_0 GGUFs converted for the MLX 8-bit port's llama.cpp
baseline rows (Q8_0 quantization is deterministic; bartowski's imatrix does not affect it). Plan and history:
[impl-notes/llama3-gguf-port-plan.md](../impl-notes/llama3-gguf-port-plan.md); diaries
[llama3-q80-mac-gpu.md](../optimization-diaries/llama3-q80-mac-gpu.md),
[llama3-q80-iphone-gpu.md](../optimization-diaries/llama3-q80-iphone-gpu.md).

## Files and reference

- `models/llama3/gguf.py`: a numpy GGUF v3 reader (header, metadata, tensor infos, mmapped raw rows), Q8_0 split /
  dequant, `unpermute_qk`.
- convert_hf_to_gguf stores the Q / K rows permuted for llama.cpp's adjacent-pair ("NORM") RoPE. A row permutation
  within each head: undone at fold (exact, the quantization blocks run along K), so lokinfer's rotate-half RoPE ops
  apply unchanged.
- RoPE: transformers' llama3 `inv_freq` of the model's config, which equals `base / rope_freqs.weight` (the GGUF's
  factors 1 .. 32 for the 3B, .. 8 for the 8B) within 1.4e-7.
- `models/llama3/reference_gguf.py`: the model in torch on the file (dequant on the fly; float64 exact, f16 on the
  f16-rounded weights); the 3B's f16 greedy text = llama.cpp's own (`llama-cli --temp 0`) on the same file.
- Goldens: `python -m models.llama3.goldens 8b|3b --format q8_0` -> `q8_0_<size>_<case>.npz` (f16 tokens = the
  float64 argmax everywhere except one 3B medium near-tie, gap 0.0037).

## Using it

```python
from models.llama3 import model as M
sd = M.load_weights_gguf("8b-q8_0")      # the fold (once, ~ the file's size) + certified-head tables
gen = M.build_generate(sd, "8b-q8_0", "gpu", "opt", options=M.runtime_options("mac-gpu"))
dec = M.build_generate(sd, "8b-q8_0", "gpu", "opt", options=M.runtime_options("mac-gpu"), token_io=True)
toks = M.greedy_dec(gen, dec, ids, 64, kv=M.kv_cache("8b-q8_0", len(ids) + 64, "gpu"))
```

Sizes `8b-q8_0` / `3b-q8_0` (`M.GGUF`). `fold_checkpoint_gguf` writes `~/.cache/lokinfer/llama3/weights_<size>/`:
per matrix `.q` i8 [N, K] + `.s` f16 [N, K / 32], qkv / gateup rows concatenated, norms f16. The GGUF files are
looked up in `~/.cache/lokinfer/llama3/gguf/` (`LOKINFER_GGUF_DIR`) and otherwise downloaded at the pinned revision.

**Norm gains:** F32 in the file; the rmsnorm ops take f16. 9 of the 3B's gains are below f16's normal range
(|g| ~ 1e-6) and round (absolute change <= 4e-9); every other gain is exact (bf16-origin).

## Kernels

The ops `*_q80_opt` (`gemm_add`, `rmsnorm_gemm[_swiglu]`, `embedding`, `lm_head_last`, `lm_head_argmax_cert`) take
`(x, q, scales, ...)`; the host code is the 8-bit ops' with `bits = 80` (details: docs/kernels/gemm.md "Q8_0
weights"). Per row count:
- 1 row: `lk_q80_gemv_ks` (K split over 8 simdgroups, 16 int8 per lane per step, `d * sum(x q)` per block in float).
- 2-16 rows: Mac `lk_q80_gemm_fr` (llama.cpp's few-row MMA structure); iPhone `lk_f16t_gemv[_gu]_q80_nax_v32_hd`
  (tensor ops, each lane 32 contiguous int8 of two rows per 128-k step, k-permuted fragments, 8 simdgroups over K;
  the 4-bit port's design after MLX main's `affine_qmv_nax`).
- 17-1024 rows: Mac `lk_q80_gemm` (steel + a signed-byte B loader); iPhone `lk_f16t_gemm_q80_nax` 64 x 64 tiles and
  the gate-up paired SwiGLU kernel, exact half dequant (`(q ^ 0x80) | 0x6400 - 1152`, one half multiply).
- above 1024 rows: `dequant_q80` into an f16 scratch + the f16 GEMM.
- Every M > 1 path computes `x @ f16(w)^T`, `w = f16(d q)` (one rounding).
- Decode LM head: Mac the dense Q8_0 head + `argmax_f32`; iPhone the certified head (6-bit screen + the dense head's
  arithmetic on the survivors), chosen by `model.q80_cert_head` in runtime_options.json (a model-level key: read by
  `build_generate`, never passed to the runtime).

## Correctness

`tests/kernels/test_q80_gpu.py` (every path / option vs float64; tensor-op variants with `--device=iphone`),
`tests/models/test_llama3_q80.py` (8B basic + opt greedy = the goldens, logit bounds, token-io decode; its own module
so two 8B weight sets are never alive together); iPhone 3B through `bench/models/bench_llama3_iphone.py --size
3b-q8_0` (verify: short identical, medium = the near-tie).

## Baselines

- llama.cpp b12125 (= upstream for every kernel used here, research 2026-11-19): the MLX 8-bit port's Q8_0 rows,
  carried over (same files, same build).
- MLX / MLX main (Mac) and MLX Swift main (iPhone) on `bench/models/gguf_q80_to_mlx.py`'s checkpoints: the GGUF's
  weights as MLX affine 8-bit, group 32 (`q + 128`, scale `d`, bias `-128 d`: exact); mlx-lm's greedy text = llama.cpp's.
  MLX's group-32 8-bit decode is much slower than its group-64 one on the M2 Max (34 vs 24 ms at C=128, release).
- Core AI: no GGUF path, not run.

## Performance (ms, median; 2026-11-19)

| 8B, Mac GPU (M2 Max) | lokinfer | llama.cpp | MLX | MLX main |
|---|---|---|---|---|
| prefill 16 | **37.2** | 52.6 | 95.0 | 74.6 |
| prefill 128 | **231.3** | 241.1 | 321.1 | 349.5 |
| prefill 512 | **845.0** | 1003.1 | 1279.7 | 1232.4 |
| prefill 2048 | **4092.3** | 4533.8 | 4786.6 | 5007.0 |
| decode C=128 | **23.62** | 33.48 | 34.05 | 25.63 |
| decode C=1024 | **23.19** | 39.26 | 34.60 | 26.07 |
| decode C=4096 | **25.72** | 43.21 | 36.44 | 27.81 |
| decode C=16384 | **30.24** | 50.34 | 33.95 | 33.11 |

Decode: medians of 3 rounds alternating lokinfer / MLX main (15 s idle before each case), the token-io step. Decode
reads 8.0 GB of weights per token: 23.19 ms = 345 GB/s, 95 % of the measured 363.6 GB/s.

| 3B, iPhone GPU (A20 Pro) | lokinfer | llama.cpp | MLX Swift main |
|---|---|---|---|
| prefill 16 | **33.1** | 56.7 | 38.4 |
| prefill 128 | **91.9** | 122.1 | 100.9 |
| prefill 512 | **337.5** | 433.4 | 354.5 |
| prefill 2048 | **1351.9** | 1852.4 | 1387.8 |
| decode C=128 | **30.69** | 32.48 | 34.42 |
| decode C=1024 | **31.78** | 33.33 | 35.51 |
| decode C=4096 | **35.11** | 36.59 | 38.75 |
| decode C=8192 | **39.38** | 40.81 | killed (memory) |

iPhone: prof-lokinfer puts the decode GEMVs at 110-117 GB/s (the curated peak is 112) and the prefill GEMMs at
8.6-8.8 TF/s (95-97 % of 9.0): both at the device's ceilings; attention is the only kernel with a little room.
