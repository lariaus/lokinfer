# lokinfer — TODO

**Every change here is mirrored the same turn in perf/todo.json** (the dashboard's TODO column at
http://127.0.0.1:8766/: statuses, sub-items, eta, progress = this file's checkboxes of the current phase only).

Legend: `[ ]` todo, `[~]` in progress, `[x]` done. A `[x]` means tested, not just written. **Done items leave this
file** (user, 2026-11-19): the history up to then is in [todo-archive.md](todo-archive.md), older history in git and
docs/worklog.md.

## Status

- **v0.0.2 tagged (2026-11-14, local)**; v0.0.1 published at https://github.com/lariaus/lokinfer.
- Done since v0.0.2 (archive): Qwen3-ASR phase 3 (speech-to-text), Llama 3 f16 / MLX 8-bit / MLX 4-bit ports and the
  Q8_0 GGUF port (E, 2026-11-19) (ahead of the fastest baseline on every dashboard case, Mac + iPhone), prof-lokinfer
  in Rust.
- Done since: Llama 3 Q4_K_M GGUF port (F, 2026-11-28: ahead of llama.cpp on all 16 cases; archive).
- **Llama 3 MXFP8 (G) + MXFP4 (H) done 2026-11-28 (iPhone): ahead of the fastest baseline on every comparable case.**

## Goals

1. **(user, 2026-11-02) Kokoro-82M and GPT-2 124M: lokinfer #1 in every configuration** (every device × case on
   the dashboard), never regress. Kokoro is the most important model. Guarded by `tests/perf/test_dashboard_goals.py`.
2. **(user, 2026-11-02)** Other v0.0.1 models: within 5-10 % of the best baseline, ideally #1.
3. **(user)** Strictly apples to apples (same model, inputs, work and precision as the baselines).
4. **(user, 2026-11-14)** Qwen GPU always ahead of llama.cpp; GPU is what matters.
5. **(user, 2026-11-19)** Llama 3 Q8_0 and Q4_K_M: "optimize the hell out of this model and beat the fastest
   reference frameworks" (steps 14-15 of how-to-port-model.txt required, both devices).

## Llama 3 MXFP8 port (G) (user, 2026-11-28; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Model: iPhone only (the Mac's M2 Max has no MX formats in hardware / MLX's fast paths): `mlx-community/Llama-3.2-3B-Instruct-bf16`
converted with `mlx_lm.convert --q-mode mxfp8` (OCP microscaling: blocks of 32 values, one shared E8M0 power-of-two
scale, elements FP8 E4M3). Forward pass only. Goal (user): "optimize the hell out of this model and beat the fastest
reference frameworks" (steps 14-15 required). Plan + status: `impl-notes/llama3-mx-port-plan.md`.

- [x] G0 (2026-11-28 16:06: todo G / H, dashboard items, docs/impl-notes/llama3-mx-port-plan.md; F archived) Todo list + the plan doc
- [x] G1 (16:20: layout verified (mx.py = mx.dequantize bit for bit), exactness (f16: all MXFP4, all but 1 MXFP8 weight), research: MLX bit-trick decoders, Metal 4.1 native FP8 / FP4 + blockwise matmul2d (opt-in experiment); plan doc) Study the format: MLX's mxfp8 layout (packing, scale encoding, group size, which tensors are quantized: embedding / head / norms), the exact dequant (E4M3 incl. subnormals / NaN, E8M0 bias), A20 Pro (Apple10) hardware / Metal 4 support for FP8 (tensor ops, conversion instructions)
  - Search online first: OCP MX spec v1.0, MLX mlx/backend/metal/kernels/fp_quantized*.h / quantized.h (mxfp8 mode), mlx PRs adding mxfp4 / mxfp8 / nvfp4 (2025-2026), mlx_lm convert --q-mode docs, Apple Metal 4 / MSL 4 FP8 types, A19 / A20 GPU FP8 support
- [x] G2 (16:29: reference_mx.py + mx.py (= mx.dequantize bit for bit); MXFP4 f16 greedy = mlx-lm 30 / 30; MXFP8: our f16 = the float64 argmax everywhere on short; mlx-lm departs at token 12 where the f64 margin is 0.17 (MLX runs bf16 activations): the reference is right) Reference: the converted model in torch (exact dequant of the MLX arrays), checked against mlx-lm's greedy text on the same weights
  - Search online first: mlx-lm generate with mxfp8 models, MLX mx.dequantize mode="mxfp8"
- [x] G3 (16:20: plan doc Design: BITS 88 / 84 in the q8 family, bit-trick decode + power-of-two scale (exact f16(w)), native Metal 4.1 MX matmul2d as an opt-in A/B) Study for the port: which lokinfer kernels map (q8 family with an FP8 element decode + power-of-two scale: exact in half?), hardware FP8 paths on the iPhone tensor units, fusion plan reuse from the 8-bit / Q8_0 ports
  - Search online first: MLX qmv / qmm mxfp kernels, MLX Swift mx support, llama.cpp MXFP4 / FP8 Metal kernels, Apple tensor-op dtypes (mpp::tensor_ops supported element types)
- [x] G4 (16:08: DEFAULT_META Llama-3.2-3B-Instruct-MXFP8 / -MXFP4, the 3B's 8 cases) Important shapes (the 3B's Q8_0 / Q4_K_M cases) + DEFAULT_META entries
- [x] G5 (16:39: mxfp8_3b_* + mxfp4_3b_* (f16 tokens = the f64 argmax except near-ties)) Golden data (--format mxfp8, 3B)
- [x] G6 (17:32: closed: MLX Swift's numerics = mlx-lm's (same Metal kernels): its text departs from the float64 goldens only at the token-12 near-tie (bf16 activations, f64 margin 0.17); 16:26: MLX Swift main MXFP8 RECORDED (re-signed harness, profile to 12-05): prefill 33.1 / 107.2 / 378.0 / 1484.1, decode 31.91 / 32.80 / 36.08 ms, C=8192 died (memory, as on Q8_0); its verify vs the goldens pending (G5); the only exact MXFP8 baseline; 16:20: research done: MXFP8 = MLX Swift main only (no harness change); MXFP4 + llama.cpp via a lossless GGUF repack) Baselines on the iPhone: MLX Swift (main) on the same converted dir (the native engine), others that run MX formats (llama.cpp: MXFP4 only?, Core AI?)
  - Search online first: MLX Swift main mxfp8 support, llama.cpp ggml MXFP8 status, Core AI / Core ML fp8 on iOS 27
- [x] G7 (16:39: fold_checkpoint_mx / load_weights_mx (codes + E8M0 as stored; 9 bf16 gains round in f16, max 3e-8, as the Q8_0 3B); dequant_mx8 / mx4 ops CPU + GPU (agent: bit for bit, every code); basic graph = the goldens) Basic implementation: dequant op (CPU + GPU) + basic graph; op tests (incl. every E4M3 code)
- [x] G8 (16:39: tests/models/test_llama3_mx.py --run-slow 8 passed (opt + token-io short / medium, basic, lossless fold; both modes; MXFP4 medium = a near-tie at 28, margin 0.009)) E2E model test vs the goldens (iPhone 3B through the bench verify; Mac correctness via the basic / opt graphs where the kernels run)
- [x] G9 (16:39: the q8 family's fusion plan with BITS 88 / 84: fused qkv / gate|up GEMMs, rms-fused + SwiGLU paired kernels, attention_rope_kv_opt, dense head + argmax) Fusion plan (the q8 kernel family with an MXFP8 element decode)
- [x] G10 (16:51: + few-row tensor GEMV lk_f16t_gemv[_gu]_mx*_nax (f16.mx_gemv_nax_rows / _vl), rms-fused GEMV (f16.mx_rms_gemv_fused), Mac few-row MMA; test_mx_gpu.py 691 passed (Mac); 16:44: iPhone test_mx_gpu.py 511 passed (--device=iphone, tensor paths included); 16:39: agent: lk_mx.h decoders (MLX / Marlin bit tricks, scale folded: exact), GEMV (16 / 32 values per lane), tensor loaders + gu / small tiles, embedding, head, dequant; test_mx_gpu.py 511 passed (Mac); no Mac few-row / steel (dequant + f16 GEMM there), no rms-fused GEMV yet) Fused kernels implemented + tested (GEMV, few-row, tensor loaders, head, embedding)
- [x] G11 (17:08: closed: 17:04: few-row MX GEMV on (prefill 16 32.6 vs MLX 33.1), MXFP8 decode shape 8x1 (-5 %), rms-fused qkv (-1 %); prefill 16 / 128 / 512 / 2048 recorded, all best; decode cool rerun queued; first MXFP8 run: prefill 128 / 512 ahead of MLX Swift; prefill 16 61.1 vs 33.1 (few-row MX GEMV ported, A/B queued); decode measured warm; MX GEMV shape tune queued) First kernel optimization pass
- [x] G12 (17:08: rms-fused qkv GEMV (f16.mx_rms_gemv_fused, -1 % MXFP8), the q8 family's fusions (qkv / gate|up, RoPE + KV in the attention prologue); staged MX GEMM in A/B) First model optimization pass
- [x] G13 (17:08: MLX Swift main + lokinfer rows recorded: lokinfer best on all 7 comparable cases, C=8192 lokinfer-only (MLX Swift OOM)) Benchmarks on the dashboard
- [x] G14 (17:27: closed; 17:23: few-row GEMV (VL 32), staged MX GEMM (prefill 512 -5 %, 128 -9 %), decode shape 8x1, rms-fused measured (off); prefill re-record running) Kernel optimization to the best
  - Search online first: per kernel: MLX's mxfp qmv / qmm Metal kernels and their PR history
- [x] G15 (17:27: every comparable case best (7 / 7; C=8192 has no exact baseline: MLX Swift OOM); 17:08: ahead on every comparable case (prefill 32.63 / 93.93 / 339.84 / 1390.13 vs 33.14 / 107.22 / 377.95 / 1484.15; decode 30.61 / 31.72 / 35.12 vs 31.91 / 32.80 / 36.08); staged GEMM A/B pending) Model optimization until lokinfer beats the fastest baseline on every case
- [x] G16 (17:32: docs/models/llama3-mxfp8.md / mxfp4.md (agent draft + final tables), README / llama3.md links, plan doc status, diaries, guide + port details lessons, time accounting, dashboard main page = the MX models) Final doc sweep: docs/models/llama3-mxfp8.md, diaries, details docs, dashboard main page

## Llama 3 MXFP4 port (H) (user, 2026-11-28; after G; same method)

Model: iPhone only, `mlx-community/Llama-3.2-3B-Instruct-bf16` with `mlx_lm.convert --q-mode mxfp4` (blocks of 32, E8M0
scale, elements FP4 E2M1: 8 values {0, 0.5, 1, 1.5, 2, 3, 4, 6} x sign). Same goal and steps as G (H0-H16), reusing G's
plan, reference, baselines harness and kernels with an FP4 element decode.

- [x] H0-H5 (16:48: shared with G: plan doc, mx.py (mxfp4 = mx.dequantize bit for bit), reference_mx 3b-mxfp4 (f16 greedy = mlx-lm 30 / 30), DEFAULT_META, mxfp4_3b_* goldens) Plan section, format study, reference, shapes, goldens (as G0-G5, --q-mode mxfp4)
  - Search online first: MLX mxfp4 kernels (fp_quantized.h), gpt-oss MXFP4 on Apple GPUs (llama.cpp kernel_mul_mv_mxfp4, MLX), FP4 E2M1 decode tricks (LUT in registers / half construction)
- [x] H6 (17:10: closed; 16:26: MLX Swift main MXFP4 RECORDED: prefill 21.5 / 104.7 / 352.0 / 1435.5, decode 17.33 / 18.41 / 21.80 / 26.22 ms; agent building the lossless MXFP4 GGUF for llama.cpp) Baselines: MLX Swift main, llama.cpp (MXFP4 is a GGUF type: a converted GGUF of the same weights if exact)
- [x] H7-H10 (16:48: BITS 84 in the q8 family (agent), test_mx_gpu.py 511 Mac + 511 iPhone, test_llama3_mx.py (3b-mxfp4 opt / basic / fold); iPhone verify short identical, medium near-tie at 28) Basic + fused kernels with the FP4 decode, E2E test
- [x] H11-H15 (17:27: ALL 8 BEST: prefill 20.35 / 80.28 / 314.24 / 1361.14 vs best 21.52 / 104.67 / 352.04 / 1435.47, decode 16.56 / 17.55 / 20.90 / 25.08 vs 17.33 / 18.41 / 21.23 / 25.61 (few-row GEMV VL 16, staged MX GEMM, decode 4x4);  dashboard 7 / 8 best: decode 16.56 / 17.55 / 20.90 / 25.08 vs 17.33 / 18.41 / 21.23 / 25.61, prefill 16 / 128 / 2048 best; prefill 512 near (staged MX GEMM A/B running); few-row GEMV on (prefill 16 20.3 vs 21.5): prefill 16 / 128 / 2048 recorded best, 512 near (358.95 vs 352.04: staged MX GEMM being ported); decode ahead while fair, cool rerun queued; first run (fair): decode 16.46 / 17.53 / 20.89 ahead of both baselines, prefill 128 / 2048 ahead; to fix: prefill 16 (59.6 vs 21.5: few-row MX GEMV A/B queued), prefill 512 (+2 %), C=8192 (measured serious)) Optimization until lokinfer beats the fastest baseline on every case
- [x] H16 (17:32: with G16) Final doc sweep: docs/models/llama3-mxfp4.md
- [x] H17 (17:33: commit 408c0e2 (repo-local identity, private-info scan clean), bundle verified (main + v0.0.1 / v0.0.2), my-apps/lokinfer/lokinfer-bundle.zip; the user pushes from another device) After every todo task: commit + bundle zip to iCloud my-apps/lokinfer/ like before

## Open / deferred items (carried over 2026-11-19)

- [x] X1 Bug (2026-11-28 14:28: FIXED (agent): not offsets / aliasing: the two 8B 8-bit graphs need 33.5 GB of GPU memory (the basic graph's f16 weight copies were missed: 8.53 + 16.06 + 8.94 GB), above the Mac's 26.8 GB wired limit; Metal still created the buffers and the GPU read zeros. Fix in src/runtime (gpu.cpp gpuWorkingSetCheck + executable.cpp): an over-limit allocation is now an explicit error (LOKINFER_GPU_WORKING_SET_LIMIT_MB overrides; off on iOS), and freed buffers leave the residency set at once (they stayed resident until the next commit). tests/python/test_gpu_working_set.py; tests/python 260 + tests/kernels 6626 passed; 8B 8-bit slow tests 8 passed; docs/impl-notes/bug-x1-large-weights.md)
- [ ] Qwen phase 3 (DEFERRED 2026-11-14, mine: <= 56 MB of ~3.6 GB) compile the encoder and generate graphs as one
  multi-entry executable (shared arena, I4.32; phase3-plan.md F6)
- [ ] Qwen phase 3 P7 (PARKED 2026-11-15: only audio > ~5 min iPhone / > 20 min Mac is split) lockstep batched decode of split passes
  - Search online first: mlx-audio PR 783, transcribe.cpp run_batched_step_loop, MLX issues 4265 / 4819, mlx-lm PR 443
- [ ] Qwen phase 3 P10 (PARKED 2026-11-15: tooling only) iPhone sustained bench; signposts
  - Search online first: antirez qwen-asr last-layer pruning, WhisperKit sustained benchmarks, macmon
- [~] w12 dequantizing GEMM that costs ~nothing at M = 100-2048 (2026-11-10: iPhone tensor-op direct GEMM up to 112
  rows; then w12 as the Mac default: decode −15 %, memory −0.8 GB)
  - Search online first: MLX qmm loaders, llama.cpp mul_mm dequant-in-loader, Marlin / Machete / FLUTE, CUTLASS mixed-input GEMM
- [~] iPhone GPU fixed per-call latency on small models vs MLX Swift (deferred by the user 2026-11-03)
- Later (Qwen speech-to-text): speed modes (splitting with parallel / batched passes, speculative decoding) as their
  own category; iPhone binding, english-practice switch, timestamps, VAD, other languages, cold start
- CPU items: [todo-lower-priority.md](todo-lower-priority.md)
