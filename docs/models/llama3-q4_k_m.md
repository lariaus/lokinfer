# Llama 3 Q4_K_M (llama.cpp GGUF) on lokinfer

## Supported variants

The exact checkpoints lokinfer supports (model, precision lokinfer computes in, device; GPU only here, other devices in the text below):

- llama-3.1-8b-instruct GGUF Q4_K_M on Mac GPU (bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf)
- llama-3.2-3b-instruct GGUF Q4_K_M on iPhone GPU (bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf)

The Llama 3 port of [llama3.md](llama3.md) on llama.cpp's Q4_K_M GGUF files, the most used llama.cpp quantization.
Q4_K_M is a per-tensor mix:
- **Q4_K** for most matrices: 256-value super-blocks with f16 `d` / `dmin` and 8 sub-blocks of 32 values. Each
  sub-block has a 6-bit scale and a 6-bit min, and `w = d sc q - dmin m`; 4.5 bits per weight.
- **Q6_K** for the output layer and some `attn_v` / `ffn_down` layers: 16 sub-blocks of 16 values with an i8 scale
  each, and `w = d sc (q - 32)`; 6.5625 bits per weight.
- **F32** for the norm gains.

The files are used as they are. A lossless planar repack happens at fold time, with no re-quantization, and "the
model" is the exactly dequantized weights. Every `w` is exact in f32 (not always in f16: `d` is often an f16
subnormal).

The port is built on the Q8_0 port ([llama3-q8_0.md](llama3-q8_0.md)): the same graph and GGUF reader, with the kernels
in a Q4_K / Q6_K variant (`BITS = 41` / `61`) chosen per matrix.

| size | file (HF repo, pinned revision) | target | config |
|---|---|---|---|
| 8B | `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` (`bartowski/Meta-Llama-3.1-8B-Instruct-GGUF`, `bf5b95e`) | Mac GPU | as the f16 8B (untied Q6_K head) |
| 3B | `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (`bartowski/Llama-3.2-3B-Instruct-GGUF`, `5ab33fa`) | iPhone GPU | D 3072, FFN 8192, 28 layers, 24 q / 8 kv heads, head_dim 128, head tied to `token_embd` |

Plan and history: [impl-notes/llama3-gguf-port-plan.md](../impl-notes/llama3-gguf-port-plan.md), section "Q4_K_M (F)".
Diaries: [llama3-q4km-mac-gpu.md](../optimization-diaries/llama3-q4km-mac-gpu.md) and
[llama3-q4km-iphone-gpu.md](../optimization-diaries/llama3-q4km-iphone-gpu.md).

## Files and reference

- **`models/llama3/gguf.py`**:
  - `q4_k_parts` / `q6_k_parts` split the raw blocks, decoding the scales with ggml's `get_scale_min_k4`.
  - `dequant` matches gguf-py bit for bit.
  - The planar repacks are `planar_q4_k` / `planar_q6_k`; `dequant_planar` is the kernels' view of them, equal to
    the raw dequant exactly.
- **`models/llama3/reference_gguf.py`**: the model in torch on the file.
  - Sizes `8b-q4_k_m` / `3b-q4_k_m`.
  - The unpacked values and per-sub-block scales are cached on the device; unpacking with numpy on every forward was
    10x slower.
  - The 3B's f16 greedy text equals llama.cpp's.
- **Goldens**: `python -m models.llama3.goldens 8b|3b --format q4_k_m` writes `q4_k_m_<size>_<case>.npz`. The f16
  tokens equal the float64 argmax except at near-ties:
  - 3B medium: gap 0.0024.
  - 3B short at token 62: gap 0.0017. llama.cpp's own greedy text on the phone also splits here.
- **Q / K rows**: un-permuted at fold time, as in the Q8_0 port. This is exact because it moves rows only.

## Using it

```python
from models.llama3 import model as M
sd = M.load_weights_gguf("8b-q4_k_m")    # the fold (once) + formats.json
gen = M.build_generate(sd, "8b-q4_k_m", "gpu", "opt", options=M.runtime_options("mac-gpu"))
dec = M.build_generate(sd, "8b-q4_k_m", "gpu", "opt", options=M.runtime_options("mac-gpu"), token_io=True)
```

Sizes are `8b-q4_k_m` / `3b-q4_k_m` (`M.KQUANT`). `fold_checkpoint_gguf` writes per matrix:
- **Q4_K**: `.q` u8 [N, K / 2] pair-order nibbles, plus `.a` u8 [N, K / 256 * 20] meta:
  `{f16 d, f16 dmin, (u8 sc, u8 m) x 8}` per super-block. The 6-bit scales / mins are unpacked at fold time (fold
  version 2). The packed decode cost the 8B decode about 8 of 24.8 ms; the unpacked meta costs +2.8 % bytes and is
  lossless.
- **Q6_K**: `.q` low nibbles, `.a` u8 [N, K / 4] high 2 bits, and `.b` u8 [N, K / 256 * 20] meta:
  `{i8 sc[16], f16 d, pad}`.

`formats.json` maps each matrix to `q4k` / `q6k`:
- When q, k and v share a format, `qkv` is one fused matrix.
- Otherwise it is split into `qk` + `v`: two GEMMs joined by `concat_cols_f16_gpu` (14 of the 3B's layers).
- `gateup` is fused (Q4_K); `o` and `down` are per layer.

The fold's `DONE` file holds the version; older K-quant folds are redone.

## Kernels

The ops (`rmsnorm_gemm[_swiglu]_qk_opt_f16_gpu`, `gemm_add_qk_opt_f16_gpu`, `embedding_qk_opt_f16_gpu`,
`lm_head_last_qk_opt_f16_gpu`) take the format as their first argument. The host code is the 8-bit ops' with
`bits = 41` / `61`. The scales are exact in f32: `lk_q4k_so` / `lk_q6k_s` in `kernels/gpu/lk_kquant.h`.

Paths by row count:
- **1 row** (`lk_q8_gemv_ks` BITS 41 / 61):
  - Q4_K: `lk_q4k_gemv_ks_*v32`, with 32 values (one sub-block, 16 bytes) per lane and row per step, and one scale
    decode per sub-block (llama.cpp `kernel_mul_mv_q4_K_f32`'s layout). Mac `f16.q4k_gemv = 4x2v32`; on the
    iPhone the 16-value `4x4` stays faster.
  - Q6_K: the high 2 bits are masked in place. Activations are pre-scaled by `16 * 2^-(8i + 2t)` once per step, so
    each row needs only `h & mask` -> float -> fma, with no shifts or byte extracts.
- **2-16 rows**: the few-row MMA kernels on the Mac; on the iPhone, the tensor-op tiles (`f16.qk_tensor_small_rows`).
- **17-1024 rows**:
  - Mac: steel + `LkQkLoaderB`.
  - iPhone: the tensor-op GEMMs with `lkt_fload_q8` BITS 41 / 61 loaders, plus the gate-up SwiGLU kernel
    (`f16.qk_swiglu_gu`, `f16.qk_tensor_tile`).
- **Above 1024 rows**: `lk_f16_dequant_q4k` / `lk_f16_dequant_q6k` into an f16 scratch, then the f16 GEMM.
- **Every M > 1 path** computes `x @ f16(w)^T`, where `w` is rounded once from its exact f32 value.
- **Decode qkv** (token-io graph): `rmsnorm_gemv_qkv_qk_opt_f16_gpu` (`lk_qkv_rmsi_gemv`) folds the rmsnorm and computes
  the Q4_K q|k rows and the v rows (Q6_K or Q4_K) in one dispatch, written straight into qkv (no concat). Chosen by
  the model-level `model.qk_qkv_fused` (on for the iPhone; off on the Mac, where it measured no gain); shape
  `f16.qkv_rmsi`.
- **Decode LM head**:
  - iPhone 3B: the certified head (`lm_head_argmax_cert_q6h_opt_f16_gpu`, `model.qk_cert_head`): the head (= the tied
    embedding) is folded in the lossless "q6h" layout (a 5-bit plane + a 1-bit plane + the Q6_K meta, one copy); a
    screen on the 5-bit plane bounds every logit, at most 512 candidates are rescored with the dense head's own
    arithmetic, so the token equals the dense argmax. -1.3 ms vs the q6h dense head, ~-0.5 ms vs the q6k one.
  - Mac 8B: the dense Q6_K head (q6k layout) + `argmax_f32_gpu`: on the M2 Max both the certified head and the q6h
    dense head were slower (`CERT_HEAD_SIZES` in models/llama3/model.py limits q6h to the 3B; fold version 4 for the
    8B). Head shape `f16.qk_head_gemv` (shapes measured equal on the iPhone).

## Correctness

- `tests/kernels/test_qk_gpu.py` checks every path, option and format against float64; the tensor-op variants run
  with `--device=iphone`. It also covers the CPU ops and the concat.
- `tests/models/test_llama3_q4km.py`, with `--run-slow`: the 8B basic + opt greedy tokens equal the goldens, the logit
  bounds hold, and the token-io decode matches. It is its own module so two 8B weight sets are never alive together.
- The iPhone 3B is checked through `bench/models/bench_llama3_iphone.py --size 3b-q4_k_m`. Its verify step: short and
  medium identical.

## Baselines

- llama.cpp b12125 (Metal) on the same files is the only framework that runs K-quants. On the iPhone it runs in the LlamaAsr
  harness app (docs/impl-notes/iphone-baselines.md; re-signed 2026-11-28, run its chains as tracked background jobs). MLX / MLX Swift have no Q4_K
  and Q6_K, and Core AI has no GGUF path.

## Performance (ms, median)

| 8B, Mac GPU (M2 Max), 2026-11-28 | lokinfer | llama.cpp |
|---|---|---|
| prefill 16 | **42.8** | 52.1 |
| prefill 128 | **240.7** | 274.4 |
| prefill 512 | **892.0** | 1312.9 |
| prefill 2048 | **4087.6** | 5678.3 |
| decode C=128 | **16.62** | 29.84 |
| decode C=1024 | **17.43** | 31.56 |
| decode C=4096 | **19.09** | 30.71 |
| decode C=16384 | **23.79** | 36.05 |

Mac decode reads about 5 GB of weights per token; the Q4_K GEMVs run at 356-366 GB/s (95-98 % of the measured
peak), the Q6_K head at 350 GB/s.

| 3B, iPhone GPU (A20 Pro), 2026-11-28 | lokinfer | llama.cpp |
|---|---|---|
| prefill 16 | **41.7** | 57.1 |
| prefill 128 | **108.8** | 124.6 |
| prefill 512 | **409.3** | 465.8 |
| prefill 2048 | **1409.3** | 1986.6 |
| decode C=128 | **19.18** | 20.36 |
| decode C=1024 | **20.26** | 21.14 |
| decode C=4096 | **23.63** | 24.10 |
| decode C=8192 | **27.91** | 28.33 |

All 16 cases are ahead of llama.cpp (2026-11-28, recorded at thermal nominal; decode medians of 80 calls after 40
warm-ups; llama.cpp rows from its own harness on the same file). iPhone decode at C=8192 runs at the speed of light
(prof-lokinfer: 27.70 ms; attention at 94 % of bandwidth); Mac decode is ~45 % faster than llama.cpp. Measuring on the
phone: docs/benchmarking.md (thermal gate, the CoreDevice usage-assertion tunnel rule).
