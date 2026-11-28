# Llama 3 GGUF ports (Q8_0, then Q4_K_M): plan and status

User goal (2026-11-19): port Llama 3 from llama.cpp's GGUF files with `docs/how-to-port-model.txt`, "optimize the
hell out of this model and beat the fastest reference frameworks" (steps 14-15 required, both devices):

| port | Mac | iPhone |
|---|---|---|
| **Q8_0** (E) | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` `Meta-Llama-3.1-8B-Instruct-Q8_0.gguf` | `bartowski/Llama-3.2-3B-Instruct-GGUF` `Llama-3.2-3B-Instruct-Q8_0.gguf` |
| **Q4_K_M** (F) | same repo, `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | same repo, `Llama-3.2-3B-Instruct-Q4_K_M.gguf` |

Pinned revisions: 8B repo `bf5b95e`, 3B repo `5ab33fa`. Forward pass only. Todo: `docs/todo.md` sections E / F +
the dashboard TODO. Builds on the MLX 8-bit / 4-bit ports ([llama3-q8-port-plan.md](llama3-q8-port-plan.md),
[llama3-q4-port-plan.md](llama3-q4-port-plan.md)): same graph, same per-M kernel dispatch, same benches.

## Status

| step | status |
|---|---|
| E0 todo + plan | done 2026-11-19 (this doc) |
| E1 format study | done 2026-11-19 (below) |
| E2 reference | done 2026-11-19: `models/llama3/gguf.py` (reader) + `reference_gguf.py`; 3B f16 greedy text = llama.cpp's on the same file (48 tokens) |
| E4 shapes | done 2026-11-19: perfdb DEFAULT_META `Llama-3.1-8B-Instruct-Q8_0` / `Llama-3.2-3B-Instruct-Q8_0` (the 8-bit cases) |
| E3 study | done 2026-11-19 (research below) |
| E5 goldens | done 2026-11-19: `q8_0_{3b,8b}_*.npz`; f16 tokens = the f64 argmax except one 3B medium near-tie (gap 0.0037) |
| E7-E10 | 2026-11-19: dequant_q80 + BITS 80 on every q8 kernel + `*_q80_opt` ops: op tests 627 passed on the Mac and the iPhone; fold `fold_checkpoint_gguf` (3B 3.5 GB, 8B 8.3 GB); 8B opt graph: greedy / logit bounds / token-io pass |
| E6 baselines | 2026-11-19: llama.cpp (carried over), Mac MLX 0.32.4 + MLX main, iPhone MLX Swift main on `gguf_q80_to_mlx.py`'s checkpoints (same weights; verify = goldens) |
| E11-E12 | 2026-11-19: iPhone `lk_f16t_gemv_q80_nax` + gate-up / half dequant / 64x64 settings (prefill 16 42.1 -> 33.1 ms, 512 356 -> 337); Mac head choice (certified vs dense) by interleaved rounds |

## E1: the files

GGUF v3 (`models/llama3/gguf.py`): header, metadata, tensor infos (dims innermost first), data aligned to
`general.alignment` (32). Both Q8_0 files: every matrix Q8_0 (embedding and head included), norm gains F32, plus
`rope_freqs.weight` F32 [64] (the llama3 RoPE factors: 1 ... 32; `base / factor` equals transformers' llama3
`inv_freq` to 1.4e-7, so the reference keeps transformers' table). 8B: 226 Q8_0 + 66 F32 tensors, untied
`output.weight`; 3B: 197 Q8_0 + 58 F32, no `output.weight` (head = `token_embd`). Metadata: rms eps 1e-5, rope base
500000, file_type 7 (MOSTLY_Q8_0), imatrix entries (unused by Q8_0).

**Byte-identical to our existing llama.cpp Q8_0 baselines**: every tensor of both bartowski Q8_0 files equals the
Q8_0 GGUF we converted ourselves for the MLX 8-bit port's llama.cpp rows (`<baselines>/models/llama3/
Llama-3.{1-8B,2-3B}-Instruct-Q8_0.gguf`): Q8_0 is deterministic (no imatrix effect), so those rows already measured
exactly this model (with that llama.cpp build).

**Q8_0** (`block_q8_0`): 32 weights per block = f16 `d` + 32 int8 `q` (34 bytes, 8.5 bits / weight), `w = d * q`,
no offset. Rows are K / 32 consecutive blocks.

**Q / K rows** are stored permuted by convert_hf_to_gguf (`permute`: each head's rows interleaved so llama.cpp's
adjacent-pair "NORM" RoPE applies). A row permutation: un-permuted at fold (`gguf.unpermute_qk`), exact on the raw
rows since blocks run along K; then our rotate-half RoPE ops apply unchanged.

**Norm gains** are F32 (bf16-origin). 9 of the 3B's gains are below f16's normal range (|g| ~ 1e-6) and round in f16;
our rmsnorm ops take f16 gains, so the lokinfer model rounds them (absolute change <= 4e-9 per gain, far below the
f16 rules' bounds). The goldens' G-true keeps them F32 (the file's model).

## Design

1. **Fold (E7)** — `model.fold_checkpoint_gguf(size)`: per matrix a planar repack, `.q` int8 [N, K] + `.s` f16
   [N, K / 32] (the same 8.5 bits / weight, lossless; the kernels read 16-byte runs of q and the scale plane like
   the MLX ports), qkv / gateup rows concatenated, Q / K un-permuted, norms to f16, the certified head's tables.
   llama.cpp's interleaved 34-byte blocks are not 16-byte aligned (34 % 16 != 0), which costs every vector load;
   llama.cpp reads them as 2-byte units for that reason. A block-interleaved layout stays an option if a kernel
   prefers it (E14).
2. **Kernel format code `BITS = 80` ("Q8_0")** on the existing 8-bit kernels: signed int8 loads (`char4` instead
   of `uchar4`), group size 32 (`lk_qgs(BITS)`), no bias term. Every q8 kernel gets the variant: decode GEMV
   (`lk_q80_gemv_ks_*`), rms-folded GEMV, few-row MMA, steel loaders (direct / split-K / f32), the iPhone tensor
   loaders (plain, gate-up paired, small 16-row tiles), embedding, dequant, certified head rescore.
3. **Ops** — `*_q80_opt` (`gemm_add_q80_opt`, `rmsnorm_gemm[_swiglu]_q80_opt`, `embedding_q80_opt`,
   `lm_head_last_q80_opt`, `lm_head_argmax_cert_q80_opt`) with the q8 ops' signature `(x, q, scales, biases, ...)`:
   the Q8_0 ops get the scale array in the biases slot too (no bias exists; the kernels never read it), so the host
   code (`runGemmAddQ8`, `runRmsGemmQ8`, ...) is shared with `bits = 80`. `dequant_q80` (CPU + GPU) for the basic
   graph.
4. **Graph** — `build_generate` sizes `8b-q8_0` / `3b-q8_0`: the q8 opt graph with `qb = "q80"`; the basic graph
   through `dequant_q80`.
5. **Certified head** — `cert_tables_q8` generalized to the Q8_0 head (exact `w = d q`; A_k = |d q_k|).

## Research (E3, 2026-11-19; report by a research agent reading llama.cpp / MLX source)

- llama.cpp b12125 (our build) = upstream master for every kernel these ports use (418 commits since, none touching
  the Q8_0 / Q4_K / Q6_K matmuls or flash attention). Routing: 1 row `kernel_mul_mv_q8_0_f32` (N_R0 2 rows x N_SG 4
  simdgroups splitting K, 8 quants per lane, no residual fusion); 2-16 rows the few-row MMA (`mul_mv_mma`, quants to
  half via +1024, the only path fusing the following add); > 16 rows `kernel_mul_mm` (64 x 32 x 32, both operands
  staged as half) on the M2 Max, and MPP `matmul2d` (64 x 128, weights staged, f32 activations from device memory)
  on M5 / M6 / A19 / A20 = **our iPhone**. Flash attention: vec kernel below 20 query rows (no tuned entry for head
  dim 128 on M2), tensor variant on A20. Fusions: rms_norm + mul (+ add), SwiGLU; Q / K / V and gate / up stay
  separate matmuls. Blocks used in place from the mmapped file (no Metal repack).
- MLX loads GGUF Q8_0 / Q4_0 / Q4_1 quantized (Q8_0 = affine 8-bit, group 32, scale d, bias -128 d, bytes ^ 0x80:
  exact); K-quants become f16. mlx-lm / mlx-swift-lm can't generate from a GGUF -> `bench/models/gguf_q80_to_mlx.py`
  writes an MLX checkpoint with exactly these weights, which mlx-lm and MLX Swift load natively.
- Other engines on these files: Ollama / LM Studio / PocketPal / llamafile = llama.cpp; candle / mistral.rs (no Apple
  numbers); Magnitude (own Metal kernels, claimed decode +12-14 % over llama.cpp on an M1 Max) = the only
  non-llama.cpp candidate, to check whether it is runnable.

## Baselines (E6)

llama.cpp runs these files natively (b12125 = upstream for these kernels). MLX (Mac, MLX main) and MLX Swift
(iPhone) on the converted checkpoint (`gguf_q80_to_mlx.py`: the same weights, affine 8-bit group 32). The llama.cpp
Q8_0 rows recorded for the MLX 8-bit port already measured these exact files (byte-identical) with this build.

## Q4_K_M (F): format study and design (F0-F3; research report 2026-11-19 from llama.cpp source + the files)

**Type maps (read from the files; never inferred from the layer index):** llama-quantize's Q4_K_M rule
(`use_more_bits` on a counter that runs in the file's tensor order) gives irregular Q6_K layers.
- 8B: token_embd Q4_K, output Q6_K; q / k / o / gate / up Q4_K everywhere; attn_v and ffn_down Q6_K in layers 0-3, 6,
  10, 13, 16, 19, 21, 24, 27-31, Q4_K elsewhere. 4.617 GB read per decode step (27 % Q6_K).
- 3B: token_embd Q6_K = the tied head; attn_v Q6_K in 0, 1, 3, 6, 9, 10, 13, 16, 19, 23-27; ffn_down Q6_K in 0, 1, 4,
  7, 10, 13, 16, 19, 20, 23-27 (a different set). 2.012 GB per decode step (32 % Q6_K).

**Formats (exact values):**
- Q4_K, 144 B per 256 (4.5 bpw): f16 d, f16 dmin, 12 bytes of 6-bit sc / m for 8 sub-blocks of 32, 128 B of nibbles
  (32-byte chunk c: sub-block 2c in the low nibbles, 2c + 1 in the high). `w = d sc q - dmin m`: d sc and dmin m are
  exact in f32, and so is w (checked on every element of the 3B and two 8B layers). Not representable in f16 for most
  sub-blocks (d sc exact in f16 for 5-12 %); d is often f16-subnormal.
- Q6_K, 210 B per 256 (6.5625 bpw): ql[128] low nibbles, qh[64] 2-bit highs, i8 sc[16] (one per 16 values), f16 d
  last (subnormal in ~100 % of blocks). `w = d sc (q - 32)`, exact in f32.
- llama.cpp's Metal prefill / few-row dequant computes the Q4_K high-nibble scale as `d / 16.h` in half (perturbed in
  81-94 % of the 3B's blocks, up to 1.5 %): its prefill logits differ from its own CPU reference. lokinfer follows the
  exact weights (the reference = the CPU dequant).

**Design:**
1. Fold: lossless planar de-interleave, the same bytes (llama.cpp's decode bytes = ours: wins come from memory-level
   parallelism, not fewer bytes). Q4_K: nibble plane u8 [N, K / 2] re-ordered into lokinfer's 4-bit pair order (byte
   i = values 2i, 2i + 1) + a 16-byte meta plane [N, K / 256] {d, dmin, scales[12]} (one `uint4` per super-block).
   Q6_K: low-nibble plane [N, K / 2] (pair order), high-bit plane [N, K / 4] (4 consecutive values per byte) and a
   20-byte meta plane [N, K / 256] {sc[16] i8, d f16, pad} (+0.06 bpw on the Q6_K part, 4-byte aligned).
2. Kernels: new families (not BITS values of the q8 kernels: the scale arithmetic differs): decode GEMV (per lane 16
   or 32 values: Q4_K `acc += s Σ(x q) - o Σx` with s = d sc, o = dmin m in f32 per 32-value sub-block, scales decoded
   once per lane from the broadcast meta `uint4`; Q6_K `acc += s Σ(x q6) - 32 s Σx` per 16), few-row (Mac MMA, iPhone
   tensor GEMV), M > 1 loaders computing w in f32 and rounding once to half (never a half `d sc` product: lossy),
   embedding (Q4_K on the 8B, Q6_K on the 3B), head (Q6_K both).
3. Graph: per-matrix format dispatch; the fused qkv only when q, k and v share a format (else q|k fused + v separate,
   the rmsnorm computed once), gate|up always Q4_K; down Q4_K or Q6_K per layer.
4. Baselines: llama.cpp on the files (the only framework running K-quants; MLX turns them into f16); MLX / MLX Swift
   4-bit (4.5 bpw, another quantization) as cross-format reference rows; Magnitude if runnable.

**Status (2026-11-28, F11 in progress):** built as BITS 41 / 61 of the q8 kernel families (not new families; the
scale arithmetic lives in `kernels/gpu/lk_kquant.h`).
- Fold v2: the Q4_K meta plane is 20 bytes per super-block, `{d, dmin, (u8 sc, u8 m) x 8}`: the 6-bit
  get_scale_min_k4 unpack moved to fold time. A timing stub showed the packed decode cost ~8 of 24.8 ms on the 8B
  decode (Mac: 24.80 -> 17.12 ms; iPhone prefill 512: 562 -> 409 ms).
- Q4_K decode GEMV: 32 values per lane (one sub-block) on the Mac (f16.q4k_gemv = 4x2v32), 16 on the iPhone.
- Q6_K decode GEMV: high bits by masks on the lane's uint with pre-scaled activations (no shifts): Mac 17.12 -> 16.64.
- Decode qkv: `rmsnorm_gemv_qkv_qk_opt_f16_gpu` (lk_qkv_rmsi_gemv: rmsnorm folded, q|k Q4_K + v Q6_K / Q4_K in one
  dispatch, no concat), `model.qk_qkv_fused` per device (off on the Mac: no gain there).
- Head: dense Q6_K + argmax, shape `f16.qk_head_gemv`; a certified head was analysed offline and parked (5-bit screen:
  -15 % of the head bytes only; 4-bit: too loose).
- Numbers: docs/models/llama3-q4_k_m.md; history: the two optimization diaries.

**Certified Q6_K head (F11, 2026-11-28):** fold v3 stores the LM head (the 3B's tied embedding, the 8B's output) in the
lossless "q6h" layout (gguf.planar_q6h: q6 = 2 t + r; a 5-bit t5 plane of 160 bytes per 256 values {A nibbles, C bits},
an r-bit plane, the Q6_K meta) + head.cert.norms (model.cert_norms_q6h: ||w|| + 95 ||s||, 0.5 ||s|| = the exact
||e||). lm_head_argmax_cert_q6h_opt: lk_q6h_cert_screen_4x4 (t5 + meta: 5.6 bits / weight), lk_f16o_cert_select_512,
lk_q6h_cert_rescore_ks_<NSG> (lk_q6h_dot16 = the dense lm_head_last_q6h step: bit-identical, tested on exact
mathematical ties with ulp-different sums), lk_f16o_cert_argmax. model.qk_cert_head: iPhone 1, Mac 0. One copy of the
head; embedding_q6h / dequant_q6h read the same planes.
