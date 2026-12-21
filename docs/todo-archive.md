# lokinfer — TODO archive (done items)

## wav2vec2-base-960h CTC port, Mac GPU (W2V) (user, 2026-12-20 11:12)

Goal (user): native lokinfer inference for facebook/wav2vec2-base-960h (Wav2Vec2ForCTC, 94.4 M parameters): one mono
16 kHz f32 waveform (PCM16 / 32768, 1 s .. 30 s, one attention context, never split) -> frame-level CTC logits and
contiguous f32 natural-log probabilities [frames, 32] in vocabulary order (for a later forced aligner, not built here).
"All Metal, GPU model, no dependency, no surprise": the whole forward pass in one lokinfer GPU graph (the processor's
per-waveform mean / variance normalization included), a reusable model + Python entry point + a C++ CLI that runs
offline from the exported package (no Python / PyTorch / ONNX at inference). Model-level E2E tests only (waveform ->
tensor), vs the PyTorch oracle; "optimize the hell out of this model" = steps 14-15 too: beat the fastest Mac GPU
references on every case. Results on the model results page (results.html), not the E2E page. Plan:
docs/impl-notes/wav2vec2-port-plan.md. Steps = docs/how-to-port-model.txt 0-16, each through
docs/implementation-instructions.txt.

- [x] W2V.0 todo list + dashboard + plan doc (11:20-11:28; docs/impl-notes/wav2vec2-port-plan.md)
      Search online first: none (bookkeeping).
- [x] W2V.1 study the model (11:25: plan doc "Model" table; frames 1 + (N - 400) // 320): config, modeling_wav2vec2 + feature_extraction_wav2vec2 numerics (GroupNorm groups =
      channels, exact GELU, post-norm layers, weight-normed grouped positional conv + SamePad, eps 1e-5 / 1e-7)
      Search online first: wav2vec 2.0 paper (arXiv 2006.11477), HF model card, fairseq wav2vec2 source.
- [x] W2V.2 PyTorch reference (11:27: oracle 400 / 719 / 720 / 16000 / 480000 samples -> 1 / 1 / 2 / 49 / 1499 frames, f32 vs f64 max 3.5e-5) (models/wav2vec2/reference.py: oracle = processor + Wav2Vec2ForCTC eval f32 CPU, plus
      f64 and f16-weight variants for the precision rule; frame-count formula check)
      Search online first: transformers Wav2Vec2 fp16 / MPS issues, processor normalization details.
- [x] W2V.3 ops list (11:44: plan doc "Research", "Design"): reuse (gemm_bias, layernorm, gelu, add, fused LN-GEMM / GEMM-GELU / GEMM-add) vs new (waveform
      normalization, strided conv1d stack + per-channel GroupNorm, grouped positional conv, full bidirectional
      attention at <= 1499 rows, f32 log_softmax head)
      Search online first: MLX / llama.cpp conv1d kernels (im2col vs direct), metal-flash-attention, MLX sdpa (full
      attention, head dim 64), whisper.cpp encoder conv on Metal.
- [x] W2V.4 shapes (11:40: bench/perfdb.py DEFAULT_META "wav2vec2-base-960h"): 1 / 5 / 10 / 20 / 30 s (49 / 249 / 499 / 999 / 1499 frames) + edges (400 samples = 1 frame,
      stride-boundary lengths) in bench/perfdb.py DEFAULT_META
      Search online first: typical forced-alignment segment lengths (MMS / torchaudio alignment tutorials, WhisperX
      wav2vec2 alignment chunking).
- [x] W2V.5 precision + correctness rule (11:45: plan doc; torch f16 MPS errs 0.42-0.68 logits on speech, the rule demands <= 0.5 / rel L2 5e-3; weights exactly f16) (docs/correctness-testing.md) + golden data (seeded synthetic + public speech
      in the repo-safe set; private real speech from $LOKINFER_W2V_AUDIO_DIR as local-only fixtures)
      Search online first: CTC log-prob accuracy needs for forced alignment (torchaudio forced_align, MMS aligner).
- [x] W2V.6 reference frameworks on the Mac GPU: ONLY the 1-2 fastest (user, 11:50: "just 1 or 2 references (the best
      ones)"); the agent stops adding frameworks and reports what it measured (candidates: MLX mlx-audio, torch MPS);
      every case recorded on results.html.
      ~11:50: references = MLX mlx-audio fp16 (fastest; eager <= 5 s, mx.compile >= 10 s) and torch MPS sdpa fp16
      (second). Median ms 1/5/10/20/30 s: MLX ~6.3/14.4/28.4/53.7/81.3, torch 12.3/25.2/41.5/75.9/108.9 (noisy:
      up to 20 % run to run). Core AI / Core ML verified, not timed, scripts dropped.
      ~11:58: recorded on results.html (exact 30 s from s60; best variant per case), median ms 1/5/10/20/30 s:
      MLX 6.1/19.5/35.4/65.0/100.1, torch MPS 10.8/18.3/29.6/62.6/113.8 -> the target per case = the min of the two.
      Search online first: the W2V research agent's report (Core ML / MLX / Core AI / ORT wav2vec2 paths).
- [x] W2V.7 basic implementation (models/wav2vec2/model.py: fold + basic graph) + op tests for every new op
      11:52: done: tests/kernels/test_wav2vec2_gpu.py 40 passed (8 ops vs float64, model + odd shapes);
      models/kernels.cmake list; test_registry green.
      11:44: graph runs; precision: f16 q / k broke layer 11, then one chaotic frame on s30 -> every activation
      f32 (weights f16): s30 logits max 7.6e-3 vs f64 (was 1.58). Left: op tests, kernels.cmake list.
      Search online first: existing audio front-end ops (audio_cnn, attention_window) host code assumptions.
- [x] W2V.8 model E2E tests (tests/models/test_wav2vec2.py: waveform -> logits / log-probs vs the oracle; silence,
      low amplitude, impulse, seeded noise, tone, real speech, stride-boundary / uneven / 1 / 5 / 10 / 30 s lengths,
      invalid lengths, repeated + changing-length runs on one model; regression tests for padding / axis / token order)
      Search online first: docs/correctness-testing.md tiers, the Qwen3-ASR encoder tests.
      ~11:55: done: tests/models/test_wav2vec2.py, default tier 27 passed (synthetic x5, LibriSpeech 1 / 10 / 30 s,
      9 boundary / uneven lengths, repeat + changing lengths, invalid inputs, vocab order, normalization) in ~40 s;
      slow tier + 12 local real-recording windows ($LOKINFER_W2V_AUDIO_DIR) 8 passed. Worst logits max 0.19 (local
      30 s), everything else <= 0.07; argmax 100 % everywhere. Basic graph: work budget 4 GFLOP + attention in
      256-row dispatches (30 s tripped the GPU watchdog).
- [x] W2V.9 fusion plan (dispatch count per call; fusion boundaries from the fastest engines)
      ~12:02: done: plan doc "Fusion plan" (research agent: MLX = generic implicit-GEMM convs, no fusion).
      Search online first: MLX / Core ML wav2vec2 graph fusions, FlashAttention-style encoder fusions.
- [x] W2V.10 fused kernels + tests (model test again)
      12:06: opt graph v1 correct (30 s max 3e-3 vs f64); own f32 MMA flash attention (0 spills); 30 s 94.7 ms
      (MLX 100.1), 1 s 12.1 ms (MLX 6.1: positional GEMM 6.4 ms latency-bound). Left: op tests, small-M GEMMs.
      Search online first: per kernel.
- [x] W2V.11 Level 1: kernel scorecard (user 12:10: "remember level 1 level 2 level 3"): every op of the opt
      graph at the 1 / 5 / 10 / 20 / 30 s shapes vs the same op in MLX (mlx-audio's model code: conv1d, GroupNorm,
      matmul, fast.layer_norm, fast.scaled_dot_product_attention, gelu), GPU time, interleaved, dependent chains
      (bench/external/ab_gpu_time.py MODEL=wav2vec2); docs/impl-notes/wav2vec2-mac-l1-scorecard.md; fix every loser
      (losers first, specialize per shape, never regress). No forward-pass record before L1 has no loser.
      Search online first: per kernel (MLX steel GEMM / conv / SDPA f32 sources, metal-flash-attention f32 tiles).
      12:16 tool ready (MODEL=wav2vec2, 9 cases). First pass 12:14-12:20: 10 / 45 won; losers = every large-M f32
      GEMM (qkv / fc1 / fc2 / out / fp 1.03-1.41, conv stack 1.07-1.10), attention 1.32-1.44 (5-30 s), CTC head
      2-8x, pos 1.04-1.14 (1-10 s). 12:23 W2V GEMM family (12 tiles on lkm::Gemm, w2v.gemm per shape): fc1 30 s
      1.335 -> 1.06, fc1 1 s 0.75 (16x32x16). 13:12 checkpoint f16-exact -> lossless f16-weight GEMMs (lk_w2v_gemm_h);
      fc1 f16-B best tiles 0.68 / 0.93 / 0.97 / 1.02 / 1.03 (13:17). 13:35 f32-B family deleted; shifted last
      row tile (every tile full, w2v.gemm_shift): wins 5-15 % on every large-M cell -> fc1 0.90 / 0.96 / 0.96,
      qkv 10 / 30 s 0.78 / 0.96, fc2 0.95-0.99, out 10 / 20 s 0.96; left: qkv 20 s ~1.00, out 30 s 1.04. Per-shape
      tile table in w2vPick. 13:44 attention: 8 variants (R 8 / 16 rows per simdgroup, BK 32 / 48, K transposed),
      bias moved into the qkv GEMM epilogue. 14:05 attention rewrite (occupancy was capped by 17 KB threadgroup
      memory): 8 simdgroups sharing each K / V tile win every shape, attention alone 0.62 / 0.95 / 1.09 / 1.05 /
      1.15 (mha pair 0.42 / 0.74 / 0.89 / 1.03 / 1.08); CTC head on simdgroup matrices; NS 16 + head race 14:06.
      14:30 CTC head MMA 0.32-0.61 (was 2-8x); simdgroup LayerNorm (out / fp); positional conv split-K + f16 v +
      fused reduce / GELU / residual / LN: pos 0.39-0.69 at every shape; opt = default variant (model tests 35
      passed --run-slow incl. local recordings; lk_mma.h users' kernel tests 2581 passed).
      14:49 FULL PASS 2 (pressure 0): 40 / 45 won (scorecard "Full pass 2"); then fe conv threshold -> fe
      0.87 / 0.89 / 0.97 at 10-30 s. Open: mha 20 / 30 s (1.02 / 1.09), FFN pair 1 s + out 30 s (noisy, re-measure).
      14:55 attention research (agent, static disassembly): our key loop spends 153 iadd per tile rebuilding fragment
      addresses vs ~40 in the reference's -> fa2 (hoisted addresses + peeled tail tile): picked for >= 10 s.
      Guard (pressure 2): FFN pair + out won at every case. 15:01 pressure-0 re-measure: mha 20 / 30 s 1.030 / 1.116
      (attention alone ~1.09 / ~1.23) = the only open losers. 15:35: fa2 with K transposed picked for T >= 384:
      mha 20 s 0.969 (flipped), 30 s 1.022 (open); R16, register-transpose staging, lazy rescale, BK 16, 16
      simdgroups lost (deleted). New op tests tests/kernels/test_wav2vec2_opt_gpu.py. FULL PASS 3 (15:33-15:37,
      pressure 0): 43 / 45 won, avg 0.817, min 0.392, max 1.060; losers mha 30 s 1.021, fp 20 s 1.060 (range
      0.92-1.19: noise, re-race). Next: research ranked list (immediate threadgroup-load offsets, 128-bit loads
      feeding two fragments, skip empty tail simdgroups, row sum reduced once at the end).
      15:46: fp 20 s re-race 0.962 -> 44 / 45. The research list all lost (each adds GPRs past the 68-GPR
      occupancy cliff: 3 -> 2 threadgroups per core). Open: mha 30 s 1.021 (f32 vs the reference's fp16 attention).
      15:47: K^T padding 6 (mha 30 s 1.014), qkv tiles already best; f32 wall reached -> asked the user whether f16
      K / V inside attention (as the reference) is acceptable.
      16:08 user: f16 attention inputs like everyone else -> done (f16 qkv GEMM output + f16-input flash attention,
      f32 accumulation / softmax; test bounds = PyTorch fp16 envelope). L1 RESULT: 45 / 45 won, avg 0.811 (min 0.392,
      max 0.979); mha 0.444 / 0.733 / 0.807 / 0.945 / 0.964, qkv 0.425-0.962. ACCEPTED by the user 2026-12-20.
- [x] W2V.12 Level 2: forward pass at every case vs the fastest reference (MLX / torch MPS), recorded on
      results.html (lokinfer GPU); runtime options -> models/wav2vec2/runtime_options.json; every case #1.
      Search online first: per lever (dispatch gaps, command-buffer budget, fusion).
      16:20 first record (bench/l2/wav2vec2_fwd.py, 2 rounds): 0.718 / 0.990 / 0.948 / 1.023 / 0.991 (20 s LOSS;
      MLX fastest ref). GPU busy = wall: the thin L1 GEMM margins at 20-30 s carry over -> back into the GEMMs.
      - [x] lever 1: f16-staged A in the GEMMs (w2v.gemm_a16): L1 wins mid shapes, but every GEMM kind alone breaks
            the model-test bounds (inside PyTorch fp16's envelope) -> opt-in per-kind list, default none (user call)
      - [x] lever 2: 48x48 tiles (24x24 per simdgroup, K 32 / 24), research 16:30: lost 10-37 % -> deleted
      - [x] lever 3: conv0 stats K 10 / stride 5 specialization (select-chain taps): 2.59 -> 0.76 ms at 20 s, fe 20 s
            0.973 -> 0.810; record 3 on the shipped kernel: 5 / 5 won 0.642 / 0.961 / 0.879 / 0.953 / 0.972
      - [x] input normalize over many threadgroups (w2v_normalize_mt): 0.233 -> 0.020 ms at 20 s
      - [x] GEMM K 32 per barrier (32x64x32 tile; fragment loads were already paired, so no simdgroup_load rewrite):
            qkv / fc1 at M >= 384, fc2 at M >= 768: -3..-6 % at 10-30 s; L2 record 4: 5 / 5 won (noisy machine)
      - [x] widen 5 s (record 5: 0.981): profiled; no host lever (early-commit / work-budget / spin sweeps in noise);
            clean-state runs ~0.88; GEMM-bound like the long cases
      17:16 FINAL L2 (record 6, clean start): 5 / 5 won 0.616 / 0.914 / 0.867 / 0.940 / 0.942 vs MLX fp16 (the fastest
      reference at every case). ACCEPTED by the user 2026-12-20; f16 GEMM inputs declined (w2v.gemm_a16 deleted).
            Search online first: small-M GEMM tiling on Apple GPUs (split-K, 16-row tiles), attention at short T
- [x] W2V.13 export package (models/wav2vec2/export.py -> ~/.cache/lokinfer/models/wav2vec2-base-960h), C++ entry
      point + CLI (tools/lokinfer_wav2vec2.cpp). Load once, many chunks per process (user 13:28: a 46 min recording =
      ~100 chunks): batch mode over a manifest of (wav, start, end) segments or many WAVs, one model load, outputs
      streamed per chunk; the C++ object reusable across calls (symbolic length: no per-length recompile).
      Search online first: lokinfer's speech_to_text package loading (readModelSplit), WAV I/O already in src/audio.
      2026-12-20 DONE: lokinfer-ctc/1 package (189 MB, 164 blobs; lk.load_split + Wav2Vec2Ctc.from_package,
      bit-identical to the in-memory model), C++ lk::speech::Wav2Vec2Ctc (include/lokinfer/speech/wav2vec2.h) and
      lokinfer-wav2vec2 (one load; manifest PATH [START END]; JSON line + .npy per chunk; refuses < 400 samples / > 30 s,
      never splits; --bench). CLI output bit-identical to Python (tests test_package_* / test_cli_*). Commits 5970a98,
      50cca8e.
- [-] W2V.14 Level 3: DROPPED by the user 2026-12-20 ("ok ignore l3"). No E2E record; W2V.13 still ships the
      package + CLI.
- [-] W2V.15 DROPPED by the user 2026-12-20 ("finish the tasks, no more optis needed"). Was: loop L1 -> L2 again while any case is not #1 by a clear margin
      Search online first: per lever.
- [x] W2V.17 alignment E2E test (user 2026-12-20): known text + audio -> word alignments, machine-only compare of
      lokinfer Mac GPU vs the PyTorch reference (python + python_b noise floor), same CTC forced aligner as the app
      (wildcard ends, > 30 s passes split like the app), on LibriSpeech test-clean (+ public MFA word timings),
      Kokoro-generated speech (word timings from its durations) and edge clips. Doc docs/wav2vec2-align-e2e-test.md
      (next to kokoro-e2e-test.md), code tests/e2e/wav2vec2_align/. Must run and PASS.
      Search online first: torchaudio forced_align / CTC segmentation, LibriSpeech MFA alignments (CorentinJ,
      Zenodo 2619474), Kokoro KPipeline token timestamps, forced-alignment evaluation (boundary error metrics).
      2026-12-20 DONE: docs/wav2vec2-align-e2e-test.md + tests/e2e/wav2vec2_align/ (prepare / run_backend /
      compare; helpers tested by tests/python/test_wav2vec2_align_e2e.py). Aligner = the app's, line for line, checked
      identical against the app's C++ on 6 cases. Inputs: HF gilkeyio/librispeech-alignments test_clean (CC BY 4.0,
      MFA timings; the Google Drive links of CorentinJ's alignments are dead), Kokoro (KPipeline timestamps), edge
      clips. PASS twice (run 2026-12-20 + fresh-check from an empty dir): 80 items / 2777 words, 0 aligned by one
      side only, 99.96 % of boundaries within 1 frame, median error vs reference timings 56 / 56 ms. Floor = PyTorch
      fp16 (CPU-vs-MPS f32 floor was far tighter than the accepted f16 attention; -5 threshold flips counted beyond
      the floor's envelope; both rule changes after the first run, written in the doc).
- [x] W2V.16 final doc sweep (docs/models/wav2vec2.md, port details doc, diaries, plan closed) + normal test suite
      2026-12-20 DONE: docs/models/wav2vec2.md, plan closed, port details (package + CLI, task-level E2E lessons),
      diary (commit 87e3994). Normal suite (xdist, 12 workers): unit 104 passed, lit 30, pytest kernels 17505 passed;
      the 9 kernel + Qwen3-ASR transcribe / streaming failures were GPU-watchdog timeouts from the parallel run: all
      pass serially (rerun 785 passed). Left failing only: tests whose weights the user had deleted (Llama 3 1B E2E,
      dcgan, mnist, text CLI; user: ignore them for now).
      Search online first: none.

Moved out of docs/todo.md on 2026-11-19 (user: clear the done tasks from the todo file). This is docs/todo.md as it
was then, unchanged below this line; the open items it held were carried over to docs/todo.md.

---

## Qwen3.8 27B UD-Q5_K_M GGUF port, Mac GPU (Q38) (user, 2026-12-17 19:25)

Model: unsloth/Qwen3.8-27B-GGUF / Qwen3.8-27B-UD-Q5_K_M.gguf (19.9 GB), Mac GPU only, text decoder only (no vision
tower, no MTP head). Forward-pass port per docs/how-to-port-model.txt steps 0-16 including 14-15 ("optimize the hell
out of this model and beat the fastest reference frameworks"); user 2026-12-17: forward pass only, fully autonomous,
no questions. Plan + notes: docs/impl-notes/qwen38-27b-port-plan.md. Levels in order: L1 kernels at every shape ->
L2 forward pass. Memory: one big model job at a time, never hold the weights twice (Mac 32 GB, GPU working set 26.8 GB);
disk 74 GB free after deleting the Gemma 4 / Llama 8B derived files (19:31).
Architecture (config.json, model_type qwen3_5): 64 layers = 48 Gated DeltaNet linear-attention layers (conv1d k 4,
16 key heads / 48 value heads x 128, f32 state) + 16 full gated-attention layers (every 4th; 24 q / 4 kv heads,
head dim 256, output gate, partial RoPE 0.25, interleaved mRoPE 11/11/10, theta 1e7); dense SwiGLU 5120 -> 17408;
vocab 248320, untied LM head.
Exit criteria (as G4): L1 kernels win at every forward-pass shape + L2 forward pass #1 vs the fastest reference on
every recorded case, near the measured ceilings, all tests green, step 16 doc sweep; "done" only when the user reads
the recorded page and agrees.

- [x] Q38.0 todo list + dashboard (this section, perf/todo.json; G4 archived to todo-archive.md /
      perf/todo-gemma4-archive.json); GGUF download running
- [x] Q38.1 study the model (config, transformers modeling_qwen3_5 / qwen3_next, llama.cpp qwen35 graph, GGUF tensor
      list + quant mix of UD-Q5_K_M) -- done 19:37: plan doc "Q38.1" (6 weight formats, exact math, GGUF V-head tiling)
      Search online first: HF Qwen3.8 / Qwen3.5 model cards + blog, transformers models/qwen3_5 (Gated DeltaNet, gated
      attention), llama.cpp src/models qwen3next / qwen35 + ggml ssm ops (GATED_DELTA_NET, ssm_conv), unsloth UD docs.
- [x] Q38.2 PyTorch reference of the exact GGUF model (dequantized Q5_K / Q6_K / Q8_0 / F32 weights, per-layer upcast,
      transformers' Qwen3.5 text model; check vs llama.cpp greedy tokens)
      Search online first: gguf-py dequant (Q5_K, Q6_K), llama.cpp convert_hf_to_gguf.py Qwen3.5 class (A_log, dt_bias,
      conv1d layout, norm offsets), fla (flash-linear-attention) chunk_gated_delta_rule reference.
- [x] Q38.3 ops list + online research per op (Q5_K / Q6_K GEMV + GEMM, Gated DeltaNet prefill (chunked) + decode
      (recurrent), causal conv1d + state, gated RMSNorm, gated attention D=256 G=6, partial interleaved mRoPE, SwiGLU,
      LM head 248k)
      Search online first: llama.cpp ggml-metal gated_delta_net / ssm_conv kernels, MLX qwen3_next gated_delta kernel
      (mlx-lm), fla chunk / fused_recurrent kernels, GDN papers (Gated Delta Networks arXiv 2412.06464, DeltaNet
      chunkwise WY form arXiv 2406.06484), mul_mv_q5_K.
- [x] Q38.4 shapes: prefill 16 / 128 / 512 / 2048, decode C=128 / 1024 / 4096 / 16384 (refine from research)
      Search online first: Qwen3.5 / Qwen3-Next long-context usage, llama.cpp / MLX benchmark shapes for hybrid models.
- [x] Q38.5 golden data (docs/correctness-testing.md): torch greedy + float64 references at sampled prompts
      Search online first: docs/correctness-testing.md, G4 goldens (models/gemma4/goldens.py), recurrent-state precision.
      Done 20:43: 3 cases (short 23+64, medium 501+48, long 2104+24 tokens) in 44 min (torch f16 MPS streamed + float64
      CPU); f16 tokens = f64 argmax everywhere, min top-2 gaps 0.055 / 0.038 / 0.097. ~/.cache/lokinfer/qwen38/ref/.
- [x] Q38.6 reference frameworks on the Mac: llama.cpp master (Metal), MLX (mlx-lm qwen3_5 on an exact conversion),
      others if faster; all 8 cases on results.html
      Search online first: llama.cpp Qwen3.5 support PRs + Metal GDN perf issues, mlx-lm qwen3_5 / qwen3_next support,
      Q5_K -> MLX conversion options (affine 5-bit g32? exactness).
      Status 19:57: llama.cpp master updated to 3c7ab9a + rebuilt; bench/models/gguf_qwen38_to_mlx.py written + checked
      on random blocks (Q8_0 / Q5_K / Q4_K exact up to f16 scales; Q6_K / IQ4 requantized at the same bits); runs
      after the goldens + fold (one big job at a time). Other candidate: oMLX (tuned GDN kernels).
      20:06: bench/models/bench_qwen38_baselines.py written (llama-bench + mlx-lm, golden-token check first).
      Status 21:07: MLX checkpoint converted (20 GB, 6 min; MLX greedy = golden 64/64). Pilots: llama.cpp prefill 16 =
      299 ms, decode C=128 = 115.7 ms; MLX 202 / 88 ms. Recorded run (8 cases each) running since 21:02: llama.cpp
      prefill 296 / 1209 / 4852 / 19814 ms (16 / 128 / 512 / 2048); its decode (re-prefills the depth per repetition)
      then MLX next (~40 min total).
      21:22: llama.cpp decode 123 / 125 / 133 / 165 ms; MLX prefill 261 / 1316 / 4890 / 22483 ms (16 and 2048 measured
      under 150-330 MB/s swap-in: re-measure alone with LOKINFER_BOX_STAMP=1), MLX decode 72 / 67 / 68 ms (C=16384 running).
      2026-12-18 21:17: done. MLX + llama.cpp re-recorded in the L2 sessions (same session as ours). oMLX / Rapid-MLX
      checked: serving layers (batching, tiered KV cache) over mlx-lm's model code and MLX kernels, so a batch-1
      forward pass = the MLX row (sources: github.com/jundot/omlx releases, pypi rapid-mlx README).
- [x] Q38.6b measurement / tooling review (user request 2026-12-17): read the external measurement study, verify each
      claim against the tools here, adopt what helps as EXPERIMENTAL (diary "Measurement / tooling review")
      Search online first: macOS swap-in rate / memory pressure as benchmark noise; Metal pipeline hint
      threadGroupSizeIsMultipleOfThreadExecutionWidth; bootstrap CI for paired A/B ratios.
      Status 21:22: read fully; prof-lokinfer already beats it on registers / spills / disassembly; new experimental
      scripts/mac_box_state.py (swap-in rate, heat, busy procs; wired in bench_qwen38_baselines behind
      LOKINFER_BOX_STAMP=1) + ab_gpu_time ci95 / win_frac (AB_STATS=1). Next: prove or drop each on the Q5_K steps.
      Done 03:05 (2026-12-19): both adopted (docs/benchmarking.md "Machine-state stamp and per-race statistics"): the
      stamp reads the thermal pressure that voided the drifting races; ci95 / win_frac flagged the two anomalous guard
      runs. Hypotheses: sustained clock cap proven (L2 warm-up); hand-hoisted row bases tested 12-18, worse (GPRs);
      first-call ramp covered by the warm-up.
- [x] Q38.7 basic implementation + op tests (new ops: Q5_K GEMV / GEMM, GDN recurrence, conv1d state, gated norm,
      gated attention, mRoPE)
      Search online first: lokinfer Q4_K / Q6_K paths (bits 41 / 61 / 62), docs/correctness-testing.md.
      Done 20:56: basic kernels + op tests (64 pass); fold 19 GB in 111 s; basic graph (one op per step, matrices
      dequantized per call: the dequant ops are nohoist, hoisting them into init would need 52 GB) reproduces the
      golden greedy tokens; 2 s / token.
- [x] Q38.8 E2E forward-pass correctness test vs the goldens (tests/models/test_qwen38.py)
      Search online first: docs/correctness-testing.md "Model-level 8-bit rules", tests/models/test_gemma4.py.
      Done 20:56: tests/models/test_qwen38.py: basic short greedy 64/64 tokens = golden, logits worst 1.29x torch
      f16's error (bound 4x); medium / long run on the opt variant (basic: short only, like Gemma 4).
- [x] Q38.9-10 fused kernels (fusion plan + implementation + tests)
      Search online first: llama.cpp qwen35 graph fusions, MLX fused gated delta kernel, fla fused_recurrent.
      Research 20:05 done (plan doc "Q38.9-12 research"): references run GDN prefill sequentially; T=16 competes with
      mv_mma kernels, T >= 128 with 64x32 mul_mm; 8 ranked design ideas.
      Status 20:59: design in the plan doc (Q38.9 opt design): q4k native, q5k = BITS 51 in the k-quant templates, q6k /
      q80 reused, iq4 LUT GEMV; kernels start after the baselines run (no C++ edits during a run).
      21:07: Q5_K kernel family patch written (GEMV / few-row MMA / steel loader / dequant + host + Python ops; applied
      after the run); fold v2 (Q4_K native, reuses the q4k kernels) edited in models/qwen38/model.py.
      Status 21:36: Q5_K kernels (BITS 51) + no-residual gemm_{q4k,q5k,q6k,q80}_opt registered; op tests 2034 pass
      (q5k on every path, 0 spills in all q5k GEMVs); fold v2 done (Q4_K native, 112 s), basic = golden again; opt
      graph v1 (quantized GEMMs, residual epilogues, norms separate: f32 gains not f16-exact) under the model test;
      ab_gpu_time MODEL=qwen38 CASE=FMT:PROJ race harness written (vs MLX quantized_matmul).
- [x] Q38.11-12 first optimization (L1 vs MLX at every shape)
      Search online first: llama.cpp mul_mv q5_K / q6_K (register-spill fix PR #20399), MLX qmv 5 / 6-bit, Apple GPU
      convert cost (metal-benchmarks), own diaries (Gemma 4 subnormal decode).
      Status 22:06: decode GEMVs flipped with the subnormal decode (default 4x4s for q4k / q5k / q6k): q5k 0.85-0.91,
      q6k 0.86-0.90, q4k 0.83-0.89, q80 0.87 vs MLX at M = 1. Next: small-N pairs (k / v / alpha), iq4 GEMV,
      prefill rows 16 / 128 / 512 / 2048 (q5k 16 = 1.26), GDN / attention cells, then the full L1 sweep.
      Status 22:32: 16 rows: few-row subnormal decode on (q5k gate 1.03, q6k 0.96, q4k 0.90); prefill gate vs MLX:
      128 rows q5k 0.997 / q6k 0.999 / q4k 0.978, 512 0.962 / 0.962 / 0.943, 2048 0.80 / 0.79 / 0.87. llama.cpp
      kernel harness (bench/llama_compare/mm_qk_vs_llama.swift) built: q5k gate ours / llama.cpp 0.70 (M 1), 0.36 (16),
      0.82 (128), 0.78 (512). Counters at 128 rows: q5k loader MMA 77 % vs f16 GEMM 87.5 % -> steel subnormal loader
      (f16.qk_steel_sn) built + tests pass, racing. Leads: few-row NT 2 at 16 rows (-13 %), 128x64 tile at 512 (-8 %).
      Status 22:50: steel subnormal loader default on (128 rows q5k 0.974 / q6k 0.959 / q4k 0.956); 128x64 from 512
      rows for q5k / q6k; few-row NT 2 for q5k / q6k (16 rows q5k 0.896, q6k 0.841, q4k 0.884): no gate loser left
      at 1 / 16 / 128 / 512 / 2048 rows. IQ4 GEMV built (decode gate 0.957, z 0.906, gatedown 0.945). Next: NT 2
      guard race, GDN cells (race case built), attention, norms / head / embedding, iq4 at 16+ rows, k / v pairs.
      Status 23:19: per-op profile showed decode attention = 91 of 152 ms / token (basic kernel): attention_g4_dec now
      takes hd 256 G 6 (7 variants, g4.dec_g6, default gs2 ks2 + 15 splits): decode 1@128 / 1024 / 4096 / 16384 vs MLX
      0.79 / 0.65 / 0.72 / 0.77; prefill 16 rows 0.25, 128 / 512 / 2048 rows 1.79 / 2.47 / 2.96 (losers: G 6 flash
      prefill next). IQ4 few-row kernel (2-16 rows): iq4 16 rows gate 4.39 -> 0.885, z 0.943, gatedown 0.899. Open
      losers: attention prefill 128+, GDN core (T1 1.25, T512 6.2), iq4 17+ rows (dequant path).
      Status 23:55: G 6 flash prefill (packed rows): 512 rows 0.84, 32-64 rows 0.41-0.59; GDN recurrence v3 (prep +
      4-lane scan): GDN cell 16 / 128 / 512 tokens 0.78-0.89 / 0.93 / 0.98 vs MLX (was 3.8 / 5.9 / 6.0). Open losers:
      GDN T 1 (1.30: fuse the decode path), attention 128 rows (~1.02-1.07) / 2048 rows (1.33), iq4 17+ rows.
      Status 00:06: gdn_core_opt (conv + scan + gated norm in one op; T 1 = 2 fused dispatches): GDN cell 1 / 16 /
      128 / 512 tokens 1.05 (tie, noisy) / 0.82 / 0.91 / 0.97. Next: iq4 17+ rows (steel loader, ~4x loser), then
      attention 128 / 2048 rows, GDN T 1 (half-head + last-block norm or a 4-row ring conv state).
      Status 00:28: iq4 17+ rows on steel tiles with a direct IQ4 B loader (byte -> half2 codebook table in
      threadgroup memory): gate 32 / 128 / 512 rows 0.97 / 0.97 / 0.88, z 1.03 / 0.99 / 0.94-0.98 (was ~2.4 / 1.3 /
      0.96). Open: z 32 rows 1.03 (decode-bound), attention 128 / 2048 rows, GDN T 1.
      Status 00:51: G 6 flash prefill with hand-read fragments + pair-interleaved K + 2 S chains (g4.pf6_ml kp):
      ours / MLX 512 rows 0.84 -> 0.68, 2048 rows 1.33 -> 1.09, 128 rows ~0.88 (MLX noisy). Open: attention 2048
      (1.09), iq4 z 32 rows (1.03), GDN T 1 (tie).
      Status 00:57: bk 32 kp kernel from 512 rows: attention 2048 rows 1.09 -> 1.03, 512 0.675. Open: attention 2048
      (1.03), iq4 z 32 rows (1.03), GDN T 1 (tie).
      Status 01:15: GDN T 1 = one dispatch on a 4-row ring conv state with coalesced state rows (q38.gdn_dec ring
      default; dec_a / _b deleted): CHAIN 48 ours / MLX 0.99 -> 0.72 (21.3 vs 29.4 us). Open: attention 2048 (1.03),
      iq4 z 32 rows (1.03).
      Status 01:25: per-lane threadgroup tile index as one ushort (the compiler then folds each fragment offset into
      the load immediate; 290 -> 159 iadd per 128 MMA): attention 2048 rows 1.035 -> 0.978 (flipped), 512 0.639.
      Open: iq4 z 32 rows (1.03); then small-N pairs, norms, head, embedding, full L1 sweep.
      Status 01:28: iq4 z 32 rows parked (not the decode, not occupancy: table-free timing hack also 1.037). Full L1
      sweep started (checklist: measure everything, then rank): role x format from the GGUF header, rows 1 / 16 /
      128 / 512 / 2048, results -> perf/l1/qwen38-mac-l1.jsonl. Batch 1 = q5k / q6k gate + gate -> down.
      Status 01:50: batches 1-2 (50 cells): only 128-row k-quant cells lost (1.03-1.07) -> split-K with the subnormal
      loader, target 768 (models/qwen38/runtime_options.json): all six flipped to 0.935-0.962, 11 guard cells faster.
      Next: batch 3 (q8_0 k / v / alpha / out, iq4 gate / z / down, q4k, head, embedding, norms), then rank.
      Status 02:16: batch 3 (55 cells: q8_0 / iq4 / q4k / qo) all 0.79-0.99; tiny decode cells re-raced at CHAIN 48
      (q8_0 k 0.52, iq4 z 0.90). LM head q6k 1.045 -> 0.902 (subnormal f32 GEMV 8x2s, qwen38 runtime option).
      Open: q8_0 alpha 128 rows 1.37 (lever: one N 96 beta|alpha projection), iq4 z 32 rows 1.03 (parked);
      unmeasured: embedding, norms, elementwise, GDN 2048, attention 16 rows.
      Status 02:26: q8_0 alpha 128 rows 1.365 -> 0.810 (split-K up to 64 slices, 32x32 tiles for N <= 64); open:
      alpha decode (MLX overlap artifact; lever = beta / alpha inside the GDN decode), iq4 z 32 rows (parked).
      Status 02:44: independent GEMVs were barrier-serialized by their (idle) scratch: KernelEntry::scratchIdle for
      the q8-family GEMMs at M = 1 -> alpha decode 8.4 -> 2.9 us (5.29 -> 1.86; GDN qkv / z / beta / alpha now overlap
      in the model). Full test suite running. Next: q8_0 k 512 rows (1.01 at CHAIN 1), record GDN + attention cells.
      Status 04:06: L1 record 117 / 119 won (geomean 0.866; bench/external/l1_summary.py): GDN T 1-2048 0.70-0.96,
      attention decode 0.71-1.00 / prefill 0.22-0.98 recorded; compile-time B-loader guard (q8_0 / iq4) -> iq4 cells
      -2..-3 %. Open: q8_0 k 512 1.003, alpha decode 1.87 (48-way overlap cell). Unmeasured: rmsnorm, rope, kv write,
      sigmoid_mul, silu_mul, embedding (new harness case next).
      Status 04:48: small-op case q38s:OP (rms / qnr / knr / sigmul / silumul / kvw / emb x 5 row counts): opt rmsnorm
      (registers, half4, simd_sum) + fused head norm + RoPE op -> rms 0.47-0.67, qnr 0.24-0.57, knr 0.33-0.59 (were
      up to 2.8). Batch B losers: emb 512 / 2048 (2.0), kvw 1 / 2048 (1.48 / 1.45), sigmul 512 (1.05): vectorized
      variants (8 values / thread q4k embedding, 16-byte kv copies, half4 sigmoid_mul; options, bit-identical
      tests pass) racing.
      Status 05:11: vectorized variants recorded, picked by size (v 8 lost at <= 128 rows: launch-bound): emb 0.08-0.58,
      kvw 0.63-0.98, sigmul 0.50-0.92, silumul 0.77-0.98; decode attention 16384 keys: cap 432 keys per split (38
      splits) 0.998 -> 0.893. L1 152 / 154 won (geomean 0.772). Open: q80:alpha decode 1.866, q80:k 512 1.003.
      Status 05:42: alpha decode: early commit split the 48-call chain into 4 command buffers (GPU idle on encode; the
      L1 harness now runs our arm in one command buffer like MLX, docs/benchmarking.md); beta | alpha packed into one
      N 96 GEMM (vLLM in_proj_ba) + f16.q8_gemv_small 4x4 for N <= 128: q80:ba 0.85 / 0.14 / 0.36 / 0.93 / 0.67,
      alpha retired. L1 153 / 154 won (geomean 0.762). Open: q80:k 512 rows 1.003.
      Status 06:45: q80:k 512: ten kernel variants lost; gpu_counts showed 7 barriers between 8 independent GEMMs (the
      idle-scratch fix of 02:44 covered M = 1 only). f16.q8_overlap (direct, unsplit calls declare the scratch idle) +
      f16.q8_splitk_direct 1024:512 (qwen38): 1.018 -> 0.973 raced, ba 512 0.96 -> 0.73, guards equal or better;
      q80 tests 1199 passed (bit-identical overlap test). Next: rest of the q8-family tests, record the cells, then L2.
      Status 06:51: recorded (3860 + 1199 tests passed): L1 154 / 154 won, geomean 0.757, max 0.990. Next: L2.
      L1 ACCEPTED by the user 2026-12-18 09:27 ("you can move on to l2"). Margin widening continues alongside L2.
      User 09:35: after L2 is finished they may ask for more L2 speed, which reopens L1 first (kernels -> fwd).
- [x] Q38.13 results.html entries + homepage shapes (L2 record vs the fastest reference)
      21:15: 8 / 8 cases recorded on results.html (summary.json won 8 / 8).
- [x] Q38.14-15 beat every reference on every case (L1 then L2)
  Search online first: llama.cpp Metal decode command-buffer splitting (#32947, n_cb), GDN chunked prefill (#34615),
  mlx-lm qwen3_next gated delta kernels; Apple docs on residency sets / wired memory for multi-GB working sets.
      Status 09:20 (L2, not recorded): prefill wins all 4 (0.66-0.76 vs llama.cpp / MLX). Decode lost 1.27-1.46 on
      defaults: 6 command buffers per step cost ~27 ms of GPU idle; gpu.early_commit 0 -> steady 56-60 ms vs MLX
      67-71. Drifting slow phases traced to 18.6 GB of swap in use (gone after the 09:15 reboot). Balanced
      ours / MLX rounds (bench/l2/qwen38_fwd.py) running for decode C=1024 / 16384.
      Status 10:45: gpu.early_commit 0 default; load memory fixed (wired as it goes + uncached reads, commit a07d5b8).
      Rounds (both engines capped ~700-800 MHz): decode C=1024 0.763, C=4096 0.852, C=16384 1.015 (LOSER). Counters:
      q5k decode GEMV ALU-bound at the low clock (ALU limiter 93 %); racing 8-row GEMV variants at L2.
      PAUSED by the user 10:41. 8-row race half done (A 4x4s 76.6, B q5k 4x8s 79.0, C q5k+q6k 4x8s 79.5 ms; first
      half of A B C C B A only, not conclusive); 4x8s / 2x8s variants uncommitted.
      Status 20:20: steady-state
      racing (last 100 of 150 back-to-back calls): q5k + q6k GEMV 4x8s won 1-3 % capped but lost 9 % at L1 (full
      clock, q5k:gate 0.92 -> 1.00): reverted to 4x4s, 4x8s / 8x8s deleted;
      SwiGLU GEMV fusion raced, no gain, deleted. 20:40: both engines' timers timed the GPU clock-drop window (+-10 %);
      with LOKINFER_BENCH_WARM_S=6 (sustained state) decode C=1024 0.732, C=16384 0.796 vs MLX: no loser. Attention
      one-butterfly scores lost (2x), deleted.
      Status 21:15: L2 RECORDED (perf/results.json, both engines in one session, sustained state, warm-up 6 s): 8 / 8
      won on the results page. vs MLX: prefill 16 0.838, decode C=128 / 1024 / 4096 / 16384 0.800 / 0.818 / 0.847 /
      0.800; vs llama.cpp: prefill 128 / 512 / 2048 0.728 / 0.698 / 0.676. Not closed: the user decides. Margin
      widening continues (autonomous mode).
      Status 22:56: margin widening: Q5_K GEMV merges the 5th bits into the f16 halves (byte * 0x1001 + free iadd
      shifts, no layout change; a p-order layout for every kernel slowed 16-row kernels, reverted): decode C=1024
      median 84.9 -> 81.8 ms, L1 q5k:gate 0.941 -> 0.907, no cell worse; L1 154 / 154 (geomean 0.756). Next: same
      trick for the Q6_K GEMV high bits.
      Status 23:37: Q6_K GEMV highs merged the same way (56 -> 48 GPRs): L1 equal, sustained decode -0.9 % (ABBA).
      Status 00:10: per-op decode profile: GEMVs ~90 % (q5k 50 %, q6k 26 %); Q5_K merge rewritten with every shift
      fused (418 -> 406 instructions, L1 equal, decode ABBA slightly faster). Row-offset hoist and a Q6_K rewrite: no
      gain, dropped. Next: prefill 16 profile (smallest prefill margin, 0.838 vs MLX).
      Status 00:33: prefill 16 profile: 16-row q5k / q6k GEMMs 70 %. Few-row loader: Q6_K bits merged (16-row cells
      -2.5..-4.9 %); Q5_K merge lost (+1.7 %), kept the old path. Tiled loader (128+ rows) merge racing.
      Status 01:39: tiled loader merge equal at 128 / 512 (kept). Few-row loader ALU-bound (counters 81 %): the subnormal
      unit folded into the scale (bit-identical): 16-row q6k -7 %, q5k -0.5..-2.7 %, q4k -4 %. L1 154 / 154 (0.753).
      Next: re-measure L2 prefill 16 / 128 (both engines), then decode energy.
      Status 02:05: Q5_K bit merge in the few-row loader now wins (-1.2..-3 % at 16 rows). L2 prefill 16 check 178.0 vs
      MLX 209.8 ms. L2 re-record running (both engines, same session, sustained state).
      Status 02:36: L2 RE-RECORDED 8 / 8 on results.html: vs MLX prefill 16 0.800, decode C=128 / 1024 / 4096 / 16384
      0.765 / 0.740 / 0.718 / 0.754, prefill 128 / 512 0.762 / 0.747 (vs the fastest recorded ref); prefill 2048 vs
      llama.cpp 0.651. Not closed: the user decides. Next: direct K-quant GEMM grid order (128-512 rows).
      Status 03:52: grid swizzle and 128-row tile options: no gain (split-K path). Q8_0 decode GEMV subnormal decode
      (8x1s): ba 2.8 -> 2.0 us, decode neutral, adopted. Next: IQ4 GEMV cells (0.945-0.98), then tiled 128-512 loaders.
      Status 05:10: 128-row GEMM at ~72 % of f32 peak (split-K kept; big2 tile lost). Re-ran the reverted 8-row GEMV
      (4x8s) by mistake: same L2-win / L1-loss, reverted again. Next: ideas not yet in the diary (grep first).
      Status 06:05: Q5_K decode GEMV 32 values per lane (v32s) + one-pass NSG for K 5120 / 6144: sustained decode
      C=1024 -3.3 % (4x4v32s); L1 K 5120 cells -3..-4 %; balanced L1 guard race of qo / zout / gate / gatedown running.
      Status 06:34: DONE, user-confirmed 2026-12-19 ("perf goals reached"): L1 154 / 154, L2 8 / 8 recorded. The
      Q5_K v32s GEMV stays uncommitted pending the golden test (see diary).
- [x] Q38.16 doc sweep (docs/models/qwen38.md, how-to-port-model-details.md, diaries, guide details) + normal Mac test suite
      Status 21:28: docs swept (models/qwen38.md L2 table + measuring, port / transformer details, plan table, time
      accounting). Tests: unit 95 / 95, lit 30 / 30, tests/models/test_qwen38.py --run-slow 7 passed / 3 skipped; the
      full pytest tier projected ~2.5 h (3 % in 5 min) and was stopped: it runs at the pre-tag full test.
      Status 06:58: DONE. Docs swept again (model doc L2 table, guide / port details, plan, time accounting, test-tier
      rule in correctness-testing.md). Normal Mac suite green: unit 95 / 95, lit 30 / 30, pytest 17800 passed / 0 failed
      (3 shards by file, ~12 min). Qwen3.8 port COMPLETE (forward pass, Mac GPU), user-confirmed 2026-12-19.

- Done since: v0.0.3 full test + tag (T, 2026-12-08) and the embedding options (E, 2026-12-08: LOKINFER_MODELS, next tag); both archived.
- **iPhone Llama-3.2-1B f16 decode megakernel (K) COMPLETE, user-approved 2026-12-14**: forward pass x1.001-1.009
  vs the per-op graph, E2E x0.996-1.074; stopped at the hardware limit (DRAM ~113 GB/s: at most x1.04-1.06 left, not
  worth it; docs/megakernels/theoretical-limits.md). Normal suite + megakernels tests green on Mac + iPhone. Archived
  off the dashboard.
- **Qwen3-ASR E2E audio pipeline (S) COMPLETE, user-approved 2026-12-13** ("audio pipeline, real time, app is complete"):
  Mac L1 792 / 792, L2 42 / 42, L3 12 / 12 #1; iPhone L1 765 / 775 (closed by the user), L2 38 / 38, L3 11 / 11 #1;
  normal test suite green on Mac + iPhone. Plan docs/impl-notes/qwen3-asr-e2e-plan.md. Archived off the dashboard.
- **L (Llama 3 E2E pipeline) COMPLETE, user-approved**: Mac 8B accepted 2026-12-06/07; iPhone 1B E2E approved
  2026-12-07 ("iphone 1B end to end approved complete": L1 closed, L2 19 / 19 #1, L3 12 / 12 #1). Archived off the dashboard. The old v0.0.3 full test on main (T) was DROPPED
  (user, 2026-12-06: main is too stale after the MLX removal; one branch only): when L is done, the full test + commit
  process restarts from step 1 on top of the latest code (next), and next becomes the single line of work.

## Full test + v0.0.3 tag on next (T) (user, 2026-12-06: restart from scratch on top of the latest code; one branch)

Method: docs/how-to-full-lokinfer-test.txt, vs v0.0.2. Starts after L (Mac 8B + iPhone 1B levels 1-3) is complete. The
old run on main was dropped (too stale after the MLX removal; archived in docs/todo-archive.md).
- [x] T1 Step 1: all tests, Mac + iPhone, release tier (--run-long), on next
  - 2026-12-07 01:39 started: Mac unit 87 passed / 2 skipped, lit 30 / 30; iPhone C++ on device 89 cases / 736485
    assertions all passed; Mac pytest release tier (39 min, whole suite: --ignore does not drop testpaths): 10834
    passed / 1 failed / 11 errors, all 12 = 8B Q8 / Q8_0 'GPU timeout' while the iPhone suite ran alongside (Mac
    free memory 9 %); alone, opt passed but basic init still timed out after the opt fixture (paging). FIX: own_process
    ported from main's uncommitted conftest, one fresh process PER GROUP (class / module functions): mixed run 27 passed +
    4 groups 16 / 16 passed, exit 0. iPhone pytest release tier next (Mac idle, no parallel 8B)
  - 2026-12-07 iPhone pytest release tier, run 1: segfault at ~3 % = TestF16_8B sent the 8B (16 GB) to the phone (GPU
    watchdog, then a crash). FIX: every 8B test local_only (f16 / Q8 / Q8_0 / Q4 / Q4_K_M; the phone holds the 1B, as
    test_llama3_e2e already did); own_process no longer execs on --collect-only. Kokoro app47m 36.7 dB = the known,
    accepted phone failure (user 2026-11-07, same value). Run 2 (chunks tests/python+kernels, then tests/models) running
  - 2026-12-07 runs 3 / 4: phone storage filled with test blobs ('cannot store blob', 147 failures) -> conftest removes
    each module's test blobs. Run 4: kernels green (1731 passed); models 251 passed / 23 failed / 1 error. Fresh-host
    reruns pass MobileNetV2 gpu-1-224-224 and Qwen-ASR gpu s111 / s300 (in the long run the host was jetsam-killed
    at s111 -> 16 Qwen GPU failures are host-death fallout). Real: Llama 1B basic long / xlong 'GPU timeout' and
    Llama 3B mxfp8 / mxfp4 basic all-zero tokens: the tests compiled with the MAC runtime options (1000 GFLOP per
    command buffer, no early commit) on the iPhone -> FIX: conftest sets LOKINFER_TEST_GPU_TARGET (iphone-gpu on
    --device=iphone), the Llama tests use it. Rerun 2 (iPhone target): opt 8 / 8, basic short / medium pass, still
    basic long / xlong 'GPU timeout' and MX basic 'init: GPU timeout'. Causes: the basic GEMM / GQA attention did not
    report their work, so the iPhone's 200 GFLOP-per-command-buffer budget never split a 2048-row basic prefill (~5
    TFLOP) -> they now call addWork; the MX basic graph dequantizes the whole 3B to f16 at init (~6.4 GB > the phone's
    ~6.1 GB) -> test_basic_matches_goldens local_only (Mac passes). Deployed (iPhone C++ 89 / 89): basic long +
    xlong now PASS on the phone; rerun 3 continues (logit bounds, then Qwen-ASR + MobileNetV2 on one host).
  - 2026-12-07 05:45 DONE. iPhone record: run 4 kernels 1731 passed (exit 0); models: everything outside the failures
    below passed; rerun 3 (fresh deploy, one host): Llama 1B basic 7 / 7 (long / xlong were GPU timeouts), Qwen-ASR +
    MobileNetV2 122 passed / 10 skipped (exit 0; run 4's 16 Qwen GPU failures = the jetsam-killed host, MobileNet 224
    passes); rerun 2: Llama 1B opt 8 / 8. Remaining phone failure: Kokoro app47m 36.7 dB (known, accepted by the user
    2026-11-07). MX basic Mac-only (passes on the Mac). Not ported: main's kv_on_device (the port broke decode on
    --device=serve: wrong tokens from step 1; it only saves test traffic) -> reverted. Open, low: one LokiHost jetsam
    kill after ~30 min of model tests (not reproduced in rerun 3); lokinfer-serve MX basic 'init: GPU timeout' on the
    Mac (in-process passes; serve keeps weights as file-backed blobs). Open: host memory growth over
    a long session (jetsam at Qwen s111); lokinfer-serve MX basic init timeout on the Mac (in-process passes)
- [x] T2 Step 2: models + baselines automatic compare (no listening wait)
  - 2026-12-07 Mac halves done alongside the iPhone pytest: Kokoro run 2026-12-07 (inputs byte-identical to 2026-11-29 -> Python refs
    reused; mac_gpu OK), Qwen-ASR run 2026-12-07 (prepare + python + python_b + mac_gpu OK, same 5 recordings). iPhone halves
    + compare.py / page.py after the iPhone pytest (one phone job at a time)
  - 2026-12-07 05:50 DONE: Kokoro PASS (225 / 225 durations identical; median similarity vs Python Mac 0.99700 / iPhone
    0.99702, baseline Py-vs-Py 0.99710; Mac<->iPhone median 0.99998; iPhone 35.6 s for 1842 s of audio); Qwen-ASR PASS
    (Mac + iPhone 55 / 55 identical to Python, WER 0). Pages: e2e-runs/kokoro/2026-12-07, e2e-runs/qwen_asr/2026-12-07
- [x] T3 Step 3: key models' perf vs v0.0.2 (perf/tags/v0.0.2.json), fix regressions (closed 2026-12-07 20:23 with T4: iPhone enc 2s x0.999, all rows <= x1.009)
  - 2026-12-07 06:10 re-record with the Mac idle + iPhone rows. Kokoro Mac GPU x0.95-1.03 (s28f +3.5 %); Kokoro
    iPhone GPU at or below v0.0.2 except real117 / s9f / s9m / s20f / s28f / rand510, measured with the phone at 'fair'
    or during a Mac build -> cooled recheck. Qwen Mac GPU: the full bench showed decode / prefill / enc +10-40 % with
    the Mac idle, but an interleaved A/B of the v0.0.2 TAG build vs next (separate worktree, same bench script) is at
    parity: decode 10 / 60 / 300 s ABBA 4 rounds within 1 % (both ~ the tag values 9.9 / 10.3 / 11.6 ms), prefill
    2 / 30 s with next first 27.1 / 137.9 vs 26.6 / 136.9, enc 30 / 111 s +0.7 % -> no code regression; the full
    bench's decode after its encoder / prefill cases runs ~10.2 -> 12-14 ms in the same process (harness effect, open).
    Qwen iPhone GPU: REAL regression prefill 2 / 5 s x1.66 / x1.76 (57.3 / 78.9 ms vs 34.7 / 45.1): v0.0.2 ran
    M <= 128 on the MLX-derived thin GEMM (f16.gemm_thin_max_rows, removed with every MLX kernel); Qwen's iphone-gpu
    has none of Llama 1B's own few-row settings. Search online first: MLX issue 3661 (skinny-M fp16 GEMM gap), MLX PR
    3863 (qmm BM=16), tessl split-K thin dispatch (K >= 2048, min(M, N) <= 128). A/B running: base vs Llama's few-row
    set (tensor_thin / small / splitk / few) vs + fused SwiGLU (bench/llama_compare/iphone_setting_ab.py, 2 rounds).
    A/B results (medians of 2 rounds, ms, prefill 2 / 5 / 10 / 30 s): base 57.3 / 79.2 / 62.7 / 141.5; Llama few-row
    keys 54.3 / 77.8 / 72.1 / 141.2; + fused SwiGLU 35.2 / 45.9 / 72.1 / 137.9; fused SwiGLU alone 39.7 / 48.5 / 62.8 /
    142.0; fused + f16.tensor_tile_swiglu 64x64 39.6 / 47.6 / 61.8 / 138.0. Cause #1: Qwen iphone-gpu still had
    f16.swiglu_split rows<=128:split (tuned for the removed MLX thin GEMM; Llama's 2026-12-07 L1 race found split is
    now the slow path). The few-row keys cost +15 % at 10 s (149 rows: small tile <= 256 or split-K >= 129) -> A/B3:
    small tile capped at 128 rows vs no split-K (all with fused + 64x64). Tool fix: iphone_setting_ab.py now keeps
    stderr / exit code (a variant run returned no result with no reason; rerun alone was fine).
    A/B3 round 1 (all with fused + 64x64 + few-row keys): small tile <= 256 rows 35.2 / 45.8 / 71.9 / 137.4; small tile
    <= 128 rows 35.2 / 45.9 / 62.0 / 137.8; no split-K 35.2 / 46.0 / 78.4 / 137.9 -> the 149-row case is slow on the
    one-simdgroup small tile (split-K helps it); winner = small128 (10 / 30 s now ahead of v0.0.2, 2 / 5 s within
    1.5-1.8 %). Round 2 running, then apply + tests + cooled re-record.
    2026-12-07 07:50 APPLIED to models/qwen3_asr/runtime_options.json iphone-gpu (A/B3 final, 2 rounds: small128 35.22 /
    45.98 / 62.02 / 137.91 vs 256-row cap 72.03 at 10 s, no split-K 78.30). Kokoro Mac s28f recheck 255.92 ms (v0.0.2
    261.92): no regression. Harness gap fixed: tests/e2e/qwen_asr/run_backend.py ios_gpu built its graphs WITHOUT the
    iphone-gpu runtime options (the exported model folder ships them), so no tuned-option change was ever checked end
    to end; now it applies them. Queued: Qwen iPhone cooled re-record (running) -> Qwen E2E ios_gpu --redo + compare ->
    Kokoro iPhone cases one session each (cool-down first).
    2026-12-07 08:35 Qwen iPhone GPU re-recorded (cooled, new defaults), vs v0.0.2: decode 2-300 s x0.992-0.995, e2e
    5-300 s x0.984-0.994 (transcripts = golden), prefill 10 / 30 / 60 / 111 / 300 s x0.988 / 0.980 / 0.976 / 0.970 /
    0.991, enc 5-300 s x0.917-0.998; left: prefill 2 / 5 s +1.8 / +2.2 % (35.29 / 46.04 vs 34.66 / 45.06), enc 2 s
    +5.2 % (9.78 vs 9.29) -> A/B4: the few-row keys switched off for the encoder graph only (encoder: scope), 3 rounds.
    Qwen E2E ios_gpu with the shipped options: PASS, 55 / 55 identical to Python, WER 0 (docs/qwen-asr-e2e-test.md).
    Kokoro iPhone GPU recheck, one session per case after a cool-down to nominal (ms, vs v0.0.2): real117 150.67 / 150.32,
    s9f 138.08 / 137.89, s9m 133.13 / 132.52, s20f 328.56 / 328.38, s28f 439.28 / 435.99 (+0.75 %): all at parity; the
    morning's s9f 149 / s9m 196 were warm-phone runs (perfdb kept the cooler rows); rand510 456.35 / 455.50. T3e DONE.
    A/B4 (3 rounds, enc 2 / 5 / 10 s, prefill 2 s): few-row keys off for the encoder graph only: enc 2 s 9.71 -> 9.18
    (-5.5 %, v0.0.2 9.29), enc 5 s 13.06 -> 14.03 (+7.4 %), 10 s / prefill 2 s unchanged -> one key helps 5 s (~65 rows),
    another costs 2 s (~26 rows). A/B5 round 1: thin off 9.73, few off 9.62 (neither) -> stopped; A/B6: encoder small
    tile off / split-K off / k64 off.
    A/B6 (2 rounds): small tile off enc 2 / 5 / 10 s 9.25 / 14.06 / 20.82 vs base 9.59 / 13.04 / 20.79; split-K off and
    k64 off no effect -> the one-simdgroup small tile costs the 2 s encoder GEMMs (<= 64 rows: cap 64 keeps the cost,
    9.75) and wins at 5 s (> 64 rows: cap 64 loses it, 14.04). Fix PENDING (after the stale sweep: the benches rebuild
    from source, LokiHost needs a redeploy): new f16.tensor_small_min_rows (small = min <= m <= max; default 0 = no
    change), encoder:f16.tensor_small_min_rows = 65 on iphone-gpu, then A/B + Qwen tests.
    Search online first (done 2026-12-07): llama.cpp Metal gates kernels by batch-size RANGES (mul_mv_ext for batch
    2-8, mul_mm above ne11_mm_min, mul_mv_id below 32; ggml-metal-ops.cpp, PR #20250 / #22711); metalBLAS dispatch
    routes by dimension band + per-shape autotune; MLX issue 3661 (llama.cpp's multi-row weight sweep stays flat to
    B = 4-8). -> a [min, max] row band for the small tile is the standard shape of this rule.
  - Step 3 as the full-test doc defines it (re-read 2026-12-07): re-run EVERY stale lokinfer row of results.html, all
    devices (references not re-run). Stale = measured before the MLX removal (2026-12-03): M6 models (ResNet-18,
    MobileNetV2, DCGAN G / D, GPT-2) + MNIST on Mac CPU / GPU + iPhone CPU / GPU, Kokoro Mac CPU (32) + iPhone CPU (16),
    Qwen Mac CPU (50) / Mac GPU (27 old) / iPhone CPU (45) / iPhone GPU (14 old) / STT Mac (11), Llama 8B Q4_K_M + Q8_0
    Mac GPU (16), Llama 3.2 3B 4bit / 8bit / MXFP4 / MXFP8 / Q4_K_M / Q8_0 iPhone GPU (48). Batches <= ~30 min, Mac and
    iPhone in parallel: Mac batch 1 (M6 + MNIST + Kokoro CPU) running.
    Progress 2026-12-07 10:10: Mac M6 / MNIST / Kokoro CPU / 8B Q8_0 + Q4_K_M re-recorded, Qwen Mac CPU running; iPhone
    M6 + MNIST + Kokoro CPU done but the phone reached 'serious' (12 / 16 Kokoro CPU rows replaced; app71f / app71m /
    s6m / s9f kept their older faster rows). bench_llama3_iphone.py has NO cool-down of its own -> iPhone chain restarted
    with scripts/iphone_wait_nominal.py before every 3B variant, Qwen CPU and each leftover Kokoro case.
    The 3B bench still heated the phone within a variant (fair after ~3 cases -> perfdb kept the older nominal rows):
    new bench_llama3_iphone.py --cool-each (idle until 'nominal', <= 300 s, before every case). Its setup takes the
    macbench lock (by design, released before the device loop), so it waits while a Mac bench step runs; iPhone chain
    reordered: Kokoro CPU leftovers (no Mac lock) first, then 3B x6 --cool-each, then Qwen iPhone CPU.
    Progress 2026-12-07 11:15: Kokoro CPU leftovers re-recorded cooled; Qwen Mac CPU opt + basic done; 3B Q8 done
    (--cool-each verified). Qwen Mac GPU basic FAILED (TypeError: float operand): 2026-11-18 Llama port moved
    @kernel_op('rope_f16_gpu') onto the public wrapper -> fixed + regression test (02f284c), re-run queued after STT.
  - 2026-12-07 Mac GPU (iPhone pytest running alongside): Kokoro 16 cases x0.94-1.04 vs v0.0.2 (real117 / s28f +3 % to
    recheck idle). Qwen3-ASR fused REGRESSED x1.01-1.43 (enc 30s x1.40, prefill 2s x1.43, decode x1.15-1.39, e2e 30s x1.17);
    mlx-removal.md says prefill 30s was not slower right after cdac24a -> a later change (Llama-driven defaults, or the
    runtime dropping stale options of the saved Qwen model). Next: interleaved A/B main vs next (prefill / decode / enc),
    then prof-lokinfer per op. One intermittent 'GPU timeout' in e2e 111s (alone: passed, 6145 ms vs 5929)
  - Qwen A/B main (pre-MLX-removal) vs next, interleaved, 3 rounds (prefill 2s / 30s, decode 60s, enc 30s): next <= main in
    every pair, round 3 next 27.2 / 157.0 / 10.22 / 54.0 ms (v0.0.2 26.7 / 136.9 / 10.3 / 47.6). NO code regression: the T3
    numbers were taken with the iPhone pytest on the Mac and drifted round to round -> re-record Qwen + Kokoro Mac GPU with
    the Mac idle (after T1). e2e 30min recorded 143.7 s (v0.0.2 114.4) under the same load
  - iPhone pytest run 3: 147 q80 failures = 'cannot store blob' (phone storage full: 63 GB of blobs, the put_tensor port kept
    every test input) -> 822 run blobs removed (8.95 GB), conftest removes each module's test blobs at module end (88a32ef,
    verified: count unchanged after a q80 run, 14 / 14 pass). Run 4: q80 onward + models + rerun of q4 lm_head_argmax_cert /
    test_attention_gqa_opt (25600/20000/64 failed in run 3, cause unknown, maybe the same storage problem)
  - Run 4: kernel chunk EXIT 0 (q4 lm_head_argmax_cert + gqa 25600/20000/64 now pass: the storage problem). Models chunk:
    Kokoro app47m (known, accepted) + Llama 1B BASIC variant greedy long / xlong + logit_bounds long FAILED (traceback at the
    chunk end; opt variant running)
- [x] T4 Step 4: key models vs the latest tag, re-run what the fixes touch (DONE 2026-12-07 20:23: every Kokoro + Qwen-ASR Mac / iPhone GPU row <= x1.009 vs v0.0.2)
  - Important models (full-test doc): Kokoro + Qwen-ASR Mac / iPhone GPU (Llama 3 not in v0.0.2 -> skipped). Preview
    2026-12-07: Kokoro all within 3 %; Qwen iPhone GPU only enc 2 s +5 % (fix queued: f16.tensor_small_min_rows);
    Qwen Mac GPU fused EVERY row +5-33 % in the full bench (idle Mac), while interleaved per-case A/Bs tag vs next were
    at parity -> running the full bench of the v0.0.2 tag build then next back to back, unrecorded, to split
    environment vs in-process harness effect.
    Search online first (done): metalSPARSE arXiv 2611.14545 (residency cost ~ buffer count; working set > 2/3 RAM
    pages), Apple residency-set docs (per-command-buffer residency cost), 'The Gap Is the Loop' NeurIPS 2026
    (bandwidth contention slows decode).
    Result 1 (v0.0.2 tag build, full bench today, unrecorded): x1.05-1.42 vs its own tag values (enc 10s 28.9 vs 21.6,
    decode 60s 13.3 vs 10.3, e2e 30min 140.4 s vs 114.4) = as slow as next's recorded rows -> NOT a code regression;
    a full-bench condition (sustained back-to-back GPU load; bench_qwen3asr_baselines.timeit notes the M2 Max GPU
    slows 15-40 % under sustained load).
    Result 2 (same session, next full bench right after the v0.0.2 one): next / v0.0.2 geomean x0.999 over 30 rows;
    decode x0.77-1.09 (noise), e2e x0.95-1.05, enc x0.94-1.10, prefill 2-300 s all slower x1.03-1.14 (60 s x1.14)
    -> ABBA A/B (4 rounds): prefill 10 / 30 / 60 s x1.015 / 0.966 / 0.989, enc 30 / 300 s x1.017 / 1.037 (within-build
    spread up to 30 %, round 1 of both at the tag values) -> Qwen Mac GPU = PARITY with v0.0.2; the gap to the tag
    numbers is the machine under sustained load (diary qwen3-asr-f16-mac-gpu 2026-12-07). Kokoro OK.
    iPhone enc 2 s FIXED 2026-12-07 10:40: A/B8 (3 rounds, process-level) encoder f16.tensor_small_min_rows=65 enc 2 / 5 /
    10 / 30 s -8.1 / -0.2 / +0.1 / +0.1 % -> iphone-gpu default; recorded enc 2 s 9.285 (v0.0.2 9.292), e2e 5 s 702.5
    (703.7, golden). MXFP4 iPhone timeout: not reproduced, re-recorded. vs_tag: no iPhone / Kokoro row flagged; Qwen
    Mac GPU fused rows (recorded 05:37 under load) flagged x1.06-1.33; a quiet back-to-back re-record drifted to
    x1.3-1.4 while cooled single cases are x1.04-1.06 -> iPhone correctness re-run: kernels 8720 passed / 0 failed, models 196 / 319 (only Kokoro
    app47m, accepted), PAUSED 11:34 (user took the phone; resume: scratchpad t1ios_resume.sh, 123 tests left). Mac cooled re-record: enc / prefill / decode within ~1-3 % of
    v0.0.2; outliers enc 2s +6.7 %, e2e 5s / 30s +4-5 %, decode 1200s x1.26 -> same-session ABBA vs v0.0.2 next; then Mac: one case per process
    after 60 s idle (run alongside the iPhone suite it was contaminated: enc 5s 49.6 ms + memory-guard skips), then the
    Mac correctness re-run, then T5.
  - 2026-12-07 16:23 status at the 1 % gate (user): 6 rows flagged after the cooled re-record. Mac decode 10s x1.014 /
    enc 1200s x1.027: next = v002 in a cooled ABBA and per kernel (enc spread = audio_cnn throttling on both builds)
    -> cool re-record queued (still > 1 % = code fix). Kokoro app47m x1.025 / app59f x1.021: FIX committed 1cbb070,
    Winograd GEMM without threadgroup memory (wino.mm_bd=2 Mac default, bit-identical, -1.6 % then -7 % in same-build
    ABBAs; tests 81 + 27 passed) -> re-record running. iPhone prefill 2s / 5s x1.018 / x1.022: v002-vs-next per-kernel
    iPhone profiles queued after the Mac re-records. Failed tries (diaries): MMA fences, transform RT 2, B per group,
    TextEncoder during ALBERT. 16:28 Kokoro re-recorded: app47m 41.66 (x0.921), app59f 43.71 (x0.915); vs_tag: 4 flags left (Mac decode 10s, enc 1200s; iPhone prefill 2s, 5s). 16:44: decode 10s cleared by the cool re-record (x1.0045); iPhone prefill 5s FIXED (LM thin GEMM 2-128 + shift, d9c097f; recorded x0.922); 8B q4 / q4km tests pass per file (step 1 done). Open: Mac enc 1200s x1.013 (encoder big tile from 8192 rows A/B queued), iPhone prefill 2s x1.017 (thin BK 128 / RB 2 variants A/B queued; K split 4 failed).
  - 2026-12-07 17:03: iPhone prefill 2s: split SwiGLU (one float-output thin tensor GEMM over [gate ; up] + swiglu_rows) up to 128 rows -> iphone-gpu default (A/B 2 rounds: 2s -0.9 %, 5s -3.1 %; iPhone kernel test 14 / 14, Mac 798 passed); recorded 2s 34.995 (x1.010, at the edge -> split K-width try next), 5s 40.08 (x0.890). BK 128 / RB 2 failed. Mac enc 1200s: big tile from 8192 rows -9 % at 1200s but +2.3 % at 300s (conv2 GEMM, 12800 rows, N = 480); 13000 rows misses the gate (2159 / 2185); new rule f16.steel_big_min_n (8192 rows + N >= 1024) A/B running
  - 2026-12-07 17:14: Mac enc 1200s FIX: f16.steel_big_min_n (big tile for >= 8192 rows AND N >= 1024; not the N = 480 conv2) -> enc 1200s -9..-10 % ABBA x2, enc 300s unchanged; mac-gpu encoder default; Qwen Mac tests + quiet re-record running. iPhone prefill 2s 3 processes 35.00 / 35.02 / 35.03 (x1.010-1.011) = still open -> split GEMM K-split width (f16.tensor_thin_f32_ks 1 / 4 vs 2) A/B next
  - 2026-12-07 17:44: iPhone CLEAN: prefill 2s 34.87 (x1.006, 8 runs 34.87-34.96), 5s 39.36 (x0.874) with split SwiGLU + K-split rule (rows<=64:4; *:1); per-N thin K split / qkv off failed. Open: Mac enc 1200s + e2e 1200s were recorded during a video call (x1.04 / x1.21; quiet A/B: enc 1200s -9..-10 % with the new rule) -> quiet re-record of enc 1200s, e2e 1200s, e2e 30min queued (waits for the call to end)
  - 2026-12-07 18:20: quiet Mac re-record: enc 1200s 2057 (x0.954) FIXED, e2e 1200s x1.002; e2e 30min 117.84 s x1.030 = the ONLY open row (runs 113.3-117.8 s; 114.1 s at 15:56 before the encoder rule) -> same-session A/B encoder rule on / off running. Also: main working tree cleaned (old state on wip/main-2026-11-30, main = next), v002 / prerem worktrees removed (user OK)
  - 2026-12-07 20:23: T4 DONE. e2e 30min A/B (ABBA, quiet): encoder rule on 111.87 / 112.03 s, off 112.15 / 111.90 s = neutral; the 117.84 s record was a slow machine state. Quiet re-record 113.00 s (x0.988). vs_tag: 0 rows over 1 % (Kokoro + Qwen-ASR, Mac + iPhone GPU; max x1.009 Mac prefill 2s / 5s, 3 runs+ each). Next: T5
  - 2026-12-07 step-3 sweep FAILURE: iPhone 3B MXFP4 prefill 512 'GPU timeout: a kernel ran too long' (2026-11-28: 314 ms;
    prefill 16 / 128 fine today, the 5 other 3B formats incl. MXFP8 fine at 512). Suspect: the staged MX4 GEMM
    (lk_f16t_gemm[_gu]_mx4st_nax, f16.mx_staged rows 17-1024) at > 128 rows, or the MX4 path vs changes since 11-28.
    Repro queued after the iPhone chain: prefill 512 / 2048 alone, then f16.mx_staged_max_rows=128.
    Repro on a FRESH host (iphone_wait_nominal restarts LokiHost): prefill 512 312.68 ms / 2048 1301.98 ms, nominal,
    PASS (11-28: 314.24 / 1361.14) -> not the staged MX4 kernel; the failing host had loaded 3B q8 / q4 / q8_0 /
    q4_k_m / mxfp8 before. Hypothesis: host memory growth -> weights re-read from flash mid command buffer (MLX issue
    3803: page-in pushed a command buffer past the watchdog). Probe queued: same host, 3B q8 -> q4 -> mxfp4 prefill
    512 with dev.memory() (footprint / available / pageins / weights_resident) between them.
    Probe (MB): fresh footprint 13 / gpu 2 / available 6131; after 3B q8 59 / 153 / 6085; after q4 60 / 153 / 6084;
    after mxfp4 60 / 153 / 6084 (no growth per model, pressure normal) and MXFP4 prefill 512 PASSED there (313.80 ms,
    after q8 379.04 / q4 311.44). Capped staged rows (128): 512 356.51 ms (slower: keep 1024). Not reproduced in 3
    tries -> full cooled MXFP4 re-record (--record --cool-each) running; if it recurs, replay the sweep's exact
    order (q8_0 / q4_k_m GGUF + mxfp8 before).
    RESOLVED: the cooled re-record (09:14) passed all 8 rows (prefill 512 313.81 ms, 2048 1303.07 ms); not reproduced in 4 tries.
  - 2026-12-07 Mac Qwen GPU BASIC prefill 1200s: 'GPU timeout' too (11-06: 127 s, passed). macOS work budget default
    0 (no split; iOS 200 GFLOP) -> a 2048-row basic chunk lands in a few command buffers of tens of seconds; since
    T1 the basic GEMM / GQA attention report work, so a budget now splits them. Test: LOKINFER_GPU_WORK_BUDGET_GFLOP=200.
    Results: budget 200 alone FAILS; LOKINFER_DEBUG_SKIP_KERNELS=lk_f16_attention_gqa PASSES (59.7 s / call) -> the
    basic attention. MLX issue 3267: macOS GPU watchdog ('Impacting Interactivity') kills long GPU work while the
    display is on. Row blocks of 256 (one dispatch each, row0 param) alone: FAILS; + budget 100 GFLOP: running.
- [x] T5 Commit + tag v0.0.3 on next (next becomes the single line of work) + bundle zip to iCloud my-apps/lokinfer/ (2026-12-07 20:30: tagged; bundle in iCloud, the user pushes)
  - 2026-12-07 20:28: build output in history (tools/prof-lokinfer-rs/target/, unpushed) removed from every commit since v0.0.2; docs/git-hygiene.md + .gitignore + tests/python/test_repo_hygiene.py so it cannot recur
  - Search online first: pytest-xdist / remote-device test sharding, llama.cpp test-backend-ops on device, MLX test
    layout (for the release-tier runtime)


## Embedding options (E) (english-practice request, 2026-12-08; ships in the next tag)

- [x] E1 `LOKINFER_MODELS` (default all; kernel lists in models/kernels.cmake, kokoro = 8 files): Kokoro-only metallib
  1.09 MB vs 16.4 MB (macOS / iOS, Debug / Release, debug info off); a missing kernel fails naming LOKINFER_MODELS
  (marker kernels lk_build_model_<name> in the metallib); `LOKINFER_BUILD_TEXT / _SPEECH / _REMOTE` options; the
  runtime needs lokinfer_ir + one compiler object (planOffsets), documented in the README; Makefiles .air directory
  fixed; Python honors LOKINFER_METALLIB. Test: tests/python/test_models_subset.py (Kokoro audio byte-identical to
  the all-models build, clear error). Not yet run on the iPhone with the Kokoro-only metallib.




**Every change here is mirrored the same turn in perf/todo.json** (the dashboard's TODO column at
http://127.0.0.1:8766/: statuses, sub-items, eta, progress = this file's checkboxes of the current phase only).

Legend: `[ ]` todo, `[~]` in progress, `[x]` done. A `[x]` means tested, not just written. Finished work is
summarized; the full item-by-item history of v0.0.1 is in git (tag `v0.0.1`, `docs/todo.md`).

## Llama 3 Q4_K_M GGUF port (user, 2026-11-19; after E; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Models: Mac `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` file `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` (rev `bf5b95e`),
iPhone `bartowski/Llama-3.2-3B-Instruct-GGUF` file `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (rev `5ab33fa`). Forward
pass only. Q4_K_M is a per-tensor mix: Q4_K (256-weight super-blocks: f16 d / dmin, 8 sub-blocks of 32 with 6-bit
scales / mins, 4.5 bits / weight) for most tensors, Q6_K (6.5625 bits / weight) for some attn_v / ffn_down layers and
the output layer. Plan + status: `impl-notes/llama3-gguf-port-plan.md`.

- [x] F0 (2026-11-19 12:20: plan doc section "Q4_K_M (F)") Todo list + the plan doc section
- [x] F1 (2026-11-19 12:20: research report: type maps of both files (irregular Q6_K layers: a file-order counter), exact formulas (w exact in f32, not f16; d often subnormal), llama.cpp Metal kernels (d / 16.h in its prefill dequant), layout options -> planar repack with the same bytes) Study the formats: block_q4_K / block_q6_K layouts and their scale packing, the exact per-tensor type map of
  both files, the bytes per decode step
  - Search online first: ggml-common.h block_q4_K / block_q6_K, ggml-quants.c dequantize_row_q4_K / q6_K (get_scale_min_k4), llama-quant.cpp Q4_K_M rules (use_more_bits)
- [x] F2 (2026-11-19 12:30: gguf.py q4_k_parts / q6_k_parts / dequant = gguf-py bit for bit (4 tensors); reference_gguf sizes 8b-q4_k_m / 3b-q4_k_m; 3B f16 greedy text = llama.cpp's (Metal)) Reference: Q4_K / Q6_K dequant in the GGUF reader, checked against gguf-py and llama.cpp's greedy tokens
  - Search online first: gguf-py quants.py Q4_K / Q6_K
- [x] F3 (2026-11-19 12:20: plan doc Design: planar Q4_K (nibbles + 16-byte meta) / Q6_K (nibbles + 2-bit plane + 20-byte meta), new GEMV / few-row / loader families with f32 per-sub-block scales, per-matrix format dispatch, split qkv when v differs) Study for the port: per-format GEMV / few-row / GEMM loaders, the mixed layers, a fold-time repack or not
  - Search online first: llama.cpp ggml-metal.metal kernel_mul_mv_q4_K_f32 / q6_K, dequantize_q4_K / q6_K in mul_mm, llama.cpp Q4_K Metal perf PRs and issues, MLX has no K-quants (note), KleidiAI / ARM repack of Q4_K
- [x] F4 (2026-11-19 13:30: DEFAULT_META Llama-3.1-8B-Instruct-Q4_K_M / Llama-3.2-3B-Instruct-Q4_K_M, the Q8_0 cases) Important shapes (same cases) + DEFAULT_META entries
- [x] F5 (2026-11-19 14:01: 8B done too; 13:35: 3B done (f16 tokens = the f64 argmax except one medium near-tie, gap 0.0024); 8B running; the reference caches unpacked values + per-sub-block scales on the device (numpy unpack per forward: 10x slower)) Golden data (--format q4_k_m), 8B + 3B
- [x] F6 (2026-11-28: closed: llama.cpp is the only K-quant baseline; Mac + iPhone rows recorded; 2026-11-19 14:24: Mac llama.cpp 8B recorded: prefill 52.1 / 274.4 / 1312.9 / 5678.3, decode 29.84 / 31.56 / 30.71 / 36.05 ms; 2026-11-19 16:24: iPhone llama.cpp 3B recorded: prefill 57.1 / 124.6 / 465.8 / 1986.6, decode 20.37 / 21.20 / 24.16 / 28.46 (its greedy tokens = the goldens up to the token-62 near-tie, gap 0.0017: valid); iPhone lokinfer 3B first run recorded: prefill 41.7 / 143.9 / 562.2 / 1409.4, decode 20.13 / 21.23 / 24.54 / 28.72) Baselines: llama.cpp on these files (Mac + iPhone; the only framework that runs K-quants); MLX / MLX Swift
  4-bit (4.5 bits / weight, another quantization) as cross-format reference rows
  - Search online first: llama.cpp b-latest Metal Q4_K speed, Ollama / LM Studio (llama.cpp inside: not separate baselines)
- [x] F7 (2026-11-19 13:55: planar repack (gguf.planar_q4_k / planar_q6_k, = the raw dequant exactly), dequant_q4k / q6k GPU ops, concat_cols_f16_gpu, fold_checkpoint_gguf with per-matrix formats (formats.json; q|k + v split in 14 of the 3B's layers), basic graph: 3B Mac medium identical, short = a near-tie at token 62; dequant_q4k / q6k CPU ops (exact, tests)) Basic implementation: dequant_q4_k / dequant_q6_k ops (CPU + GPU), basic graph; op tests
- [x] F8 (2026-11-19 14:20: tests/models/test_llama3_q4km.py 8/8 (8B basic + opt = the goldens); 13:50: 3B Mac opt short / medium identical, basic medium identical + short near-tie at 62 (gap 0.0017); tests/models/test_llama3_q4km.py (8B) waits for the 8B goldens) E2E model test vs the goldens
- [x] F9 (2026-11-19 13:30: per-matrix *_q4k_opt / *_q6k_opt ops; fused qkv when q / k / v share a format, else q|k + v GEMMs joined by concat_cols_f16_gpu; gate|up Q4_K; down per layer; Q6_K / Q4_K head + argmax) Fusion plan (per-tensor format dispatch in the opt ops)
- [x] F10 (2026-11-19 16:24: iPhone tensor paths tested in the deployed-app runs (3B opt = the goldens); 13:50: BITS 41 / 61 on the q8 GEMV (exact f32 per-sub-block scales from the meta planes), embedding, head, *_qk_opt ops (per-matrix fmt); M > 1 through dequant + f16 GEMM for now; tests/kernels/test_qk_gpu.py 49 passed (Mac); 3B opt graph = the goldens (short / medium identical); 13:50: few-row MMA, steel loader LkQkLoaderB (+ split-K, f32 split SwiGLU), tensor loaders (plain / gu / 16-row) for both formats: test_qk_gpu.py 207 passed (Mac); 3B Mac opt still = the goldens; iPhone tests running) Fused kernels implemented + tested (Q4_K + Q6_K: GEMV, few-row, GEMM loaders, head)
  - Search online first: llama.cpp kernel_mul_mv_q4_K_f32 / q6_K, mul_mv_ext q4_K
- [x] F11 (2026-11-28 15:28: closed: Q4_K meta unpack (fold v2), v32 Q4_K GEMV (Mac), masked Q6_K high bits, fused decode qkv, certified q6h head (3B); Mac decode 24.8 -> 16.6 ms, iPhone prefill all ahead; 15:11: iPhone protocol fixed (user: 7x slower than the Mac): lokinfer-only runs vs the recorded nominal llama.cpp rows, scripts/iphone_wait_nominal.py gate, LOKINFER_DEPLOY_FAST=1 deploy (seconds); waiting for nominal to record the final decode rows; 14:57: the interleave heated the phone to serious (throttled numbers): in-heat comparison already ahead at 1024 / 4096 / 8192; final 3-round interleave with 3 min pauses queued after a 15 min rest (~45 min); 14:55: certified q6h head (agent): iPhone -1.3 ms vs the q6h dense head, ~-0.5 ms vs this morning (C=1024 / 4096 20.32-20.38 / 23.63-23.67) -> on for the iPhone; on the Mac both the certified and the q6h dense head were slower -> q6h only for the 3B (CERT_HEAD_SIZES), 8B fold v4 back to q6k: Mac decode 16.63 ms; 8B tests 8/8, kernel tests 253; final interleave running; 14:37: fused qkv iPhone A/B: -0.2 to -0.6 ms at C=1024 / 4096 -> on for iphone-gpu (explicit option); phone at thermal serious, resting before absolute runs; 14:36: tunes: head / Q6_K GEMV shapes and attention splits at 1024 / 4096 / 8192 all within noise (current settings stay); iPhone decode recorded (medians): 7 / 8 best on the dashboard, C=4096 near (24.14 vs 24.10); certified 5 + 1-bit Q6_K head being implemented by an agent (~-0.4 ms); fused-qkv iPhone A/B running; 14:32: iPhone 3-round medians: lokinfer 19.63 / 20.85 / 24.14 / 28.33 vs llama.cpp 20.36 / 21.14 / ~24.1 / ~28.3: ahead at 128 / 1024, tied at 4096 / 8192 -> decode attention fixed cost (~0.6 ms / token; research done: split sweep, cos/sin once per token, combine into o_proj, lighter merge); tune batch running; 14:30: iPhone launch bug root-caused (detached chains; ios_stop_host.sh); interleave round 1 nominal: lokinfer 19.59 / 20.68 / 24.04 / 28.35 vs llama.cpp 20.27 / 21.09 / 24.09 / 28.31 (C=8192 -0.04 ms: attention research agent running); 14:03: iPhone interleave round 1: lokinfer (fused qkv) 19.84 / 20.86 at C=128 / 1024 vs llama.cpp 24.67 / 21.62 (round 2: 20.54 / 21.33), then the phone dropped off (Mac swap 14.5 GB from the X1 repro); llama.cpp app re-signed (valid to 12-05); dashboard main page = the Q4_K_M models, iPhone llama.cpp rows + today's lokinfer prefill rows recorded; 13:43: certified Q6_K head analysis (agent, offline on the goldens): 4-bit top-plane screen rejected (median 220 / 1802 candidates, tail = the vocab: net loss), 5-bit works (median 5 / 11, max 191 / 352, argmax always among them) but saves only ~15 % of the head bytes (~1.3-2.4 % of decode): parked (F-opt below); f16.qk_head_gemv (head shape: 3x4 / 6x2 / 3x2 / 2x4 / 8x2 added, K = 3072 splits evenly over 3 / 6 simdgroups) + Q6_K 3x4 / 6x2 / 3x2 GEMVs: tests pass, iPhone A/B queued; Mac A/B of the fused qkv: no gain on the Mac (fused kernel 184-199 GB/s, qkv total 2.5 vs 2.4 ms), iPhone decides; 13:40: rmsnorm_gemv_qkv_qk_opt (lk_qkv_rmsi_gemv: decode rmsnorm + q|k Q4_K + v Q4_K / Q6_K in one dispatch, no concat; model.qk_qkv_fused, default on) + test_rmsnorm_gemv_qkv 27 passed + 8B model tests 8/8; iPhone decode (thermal fair, before the fused qkv) 19.77 / 20.84 / 24.20 / 28.40 ms vs llama.cpp 20.37 / 21.20 / 24.16 / 28.46; the llama.cpp app's provisioning profile expired (the Nov 19 CoreDevice 10002 too): rebuild; research (agent): certified Q6_K head on re-split planes (top-4 + low-2 bits, no extra memory) ~-0.8 ms, Q6_K GEMV shape for K = 3072 (3x4 / 6x2), attention split A/B; iPhone benches now hold the macbench lock only during setup (parallel iPhone + Mac timing); 13:26: masked Q6_K high-bit dot: Mac decode 17.12 -> 16.64 ms; iPhone with fold v2: prefill 16 / 128 / 512 / 2048 = 41.7 / 108.8 / 409.3 / 1487 (all 4 ahead of llama.cpp now); iPhone decode tune: 4x4 stays (v32 variants 11-25 % slower); iPhone decode profile C=1024: 83 % SOL (Q4_K GEMVs 99 %, Q6_K head 90 %, qkv 79 %, ~2 ms idle); decode comparisons wait for a cool phone (thermal fair all afternoon); 13:20: Q4_K scale decode = ~8 of 24.8 ms (timing hack) -> fold v2: Q4_K meta {d, dmin, (sc, m) x 8} unpacked (+2.8 % bytes, lossless): Mac 8B decode C=128 24.80 -> 17.12 ms (-31 %, SwiGLU GEMV 366 GB/s = 98 % SOL), mac-gpu f16.q4k_gemv=4x2v32; next: Q6_K GEMVs (266-286 GB/s, ~5 ms), iPhone prefill loader; 13:10: profile Mac 8B decode C=128: 24.8 ms vs SOL 13.4 (54 %); swiglu Q4_K GEMV 12.2 ms at 193 GB/s = half the time; added lk_q4k_gemv_ks_*v32 (32 values = one sub-block per lane, one scale decode: llama.cpp mul_mv_q4_K's layout), tests pass, in-model A/B running. iPhone: prefill 128 / 512 behind llama.cpp (K-quant tensor loader decodes each weight twice + a scale per 4 values: research 2026-11-19); A/B dequant + f16 GEMM path next) First kernel optimization pass
  - Search online first: llama.cpp mul_mv.metal kernel_mul_mv_q4_K_f32 (read 2026-11-28), mul_mm.metal tensor path + dequantize_q4_K, MLX quantized_nax.h QuantizedBlockLoaderStaged (PRs 4682 / 4781)
- [x] F12 (2026-11-28: fused decode qkv (iPhone on / Mac off), certified q6h head (iPhone on, 8B keeps q6k), per-device runtime options) First model optimization pass
  - Search online first: llama.cpp ggml-metal concurrency (PR 15929), graph reorder (PR 19555), fusions (PR 14596); certified head bounds (models/llama3/model.py cert_tables_q8)
- [x] F13 (2026-11-28: Mac 8B 8 / 8 recorded (decode 16.62 / 17.43 / 19.09 / 23.79 vs llama.cpp 29.84-36.05); iPhone 3B prefill + decode recorded, llama.cpp iPhone rows recorded; main page = the Q4_K_M models) Benchmarks on the dashboard
- [x] F14 (2026-11-28: Mac Q4_K GEMVs 356-366 GB/s (95-98 %), Q6_K head 350; iPhone Q4_K GEMVs 99 % of 112 GB/s; shape / split tunes all within noise) Kernel optimization to the best
  - Search online first: per kernel: llama.cpp Q4_K / Q6_K Metal kernels and their PR history
- [x] F15 (2026-11-28 16:02: ALL 16 BEST (dashboard): iPhone decode 19.18 / 20.26 / 23.63 / 27.91 vs llama.cpp 20.36 / 21.14 / 24.10 / 28.33 (nominal, 80-call medians), prefill 41.7 / 108.8 / 409.3 / 1409 vs 57.1 / 124.6 / 465.8 / 1987; Mac 8 / 8 (decode ~45 % faster); the late iPhone gains = the certified head (~-0.5 ms) + fused qkv; the earlier 'ties' were measurement noise (20-run bench, heat, CoreDevice tunnel cancellations); recorded at nominal: iPhone decode 19.44 / 20.78 / 23.79 best, C=8192 28.52 (median of 3) vs 28.33 near (within noise); remaining lever: the attention fixed cost at long C; 15:28: Mac 8 / 8; iPhone 7 / 8 recorded at nominal (C=4096 near: 24.14 vs 24.10, before the certified head); in the same heat after the certified head lokinfer leads at 1024 / 4096 / 8192 (21.97 / 25.72 / 30.39 vs 23.08 / 26.26 / 30.78 fair): the nominal re-record is gated on the phone's thermal state) Model optimization until lokinfer beats the fastest baseline on every case
- [x] F17 (2026-11-28 16:02: commit 176ab60 (repo-local identity, private-info scan clean), bundle verified, my-apps/lokinfer/lokinfer-bundle.zip; the user pushes from another device) After every todo task is done: git add + commit (repo-local identity, private-info scan), git bundle zipped to iCloud my-apps/lokinfer/ exactly like before; no push from this Mac
- [x] F16 (16:02: llama3-q4_k_m.md (tables, kernels, head), README, both diaries, plan doc, benchmarking.md (thermal gate, tunnel rule), iphone-baselines.md, how-to-port + guide details, time accounting, dashboard main page) Final doc sweep: docs/models/llama3-q4_k_m.md, diaries, details docs, dashboard main page

- [ ] F-opt Certified Q6_K head on a 5-bit + 1-bit plane split (one copy, lossless): -15 % head bytes (~-0.4 ms iPhone); LK_CERT_K 512 for the 8B (max 352 candidates); script scratchpad q6k_cert.py (2026-11-28 analysis)
  - Search online first: certified / two-stage softmax argmax screening, llama.cpp sampling shortcuts

## Llama 3 Q8_0 GGUF port (user, 2026-11-19; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Models: Mac `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` file `Meta-Llama-3.1-8B-Instruct-Q8_0.gguf` (rev `bf5b95e`),
iPhone `bartowski/Llama-3.2-3B-Instruct-GGUF` file `Llama-3.2-3B-Instruct-Q8_0.gguf` (rev `5ab33fa`). Forward pass
only. Q8_0 = blocks of 32 weights, one f16 scale `d` + 32 int8 (34 bytes, 8.5 bits / weight), `w = d * q`, no bias.
Builds on the MLX 8-bit port (same graph, `*_q8_opt` op family, certified head). Plan + status:
`impl-notes/llama3-gguf-port-plan.md`.

- [x] E0 (2026-11-19 10:45: this section, the dashboard item, impl-notes/llama3-gguf-port-plan.md) Todo list (this section + the dashboard TODO) and the plan doc
- [x] E1 (2026-11-19 10:55: plan doc E1: Q8_0 everywhere + F32 norms + rope_freqs; 3B tied (no output.weight); Q/K rows permuted (row-only: exact un-permute at fold); both files byte-identical to our existing llama.cpp Q8_0 baseline GGUFs; 9 tiny 3B norm gains not f16-exact (documented)) Study the format: GGUF container (header, KV metadata, tensor infos, alignment), Q8_0 block layout, which
  tensors are Q8_0 / F32 (norms) / tied head in the 3B; Q/K weight row permutation done by convert_hf_to_gguf (RoPE
  layout) and what it means for our rope; whether bartowski's Q8_0 tensors equal our existing llama.cpp Q8_0 baseline files
  - Search online first: ggml docs/gguf.md, gguf-py gguf/gguf_reader.py + quants.py (dequantize Q8_0), ggml-common.h block_q8_0, convert_hf_to_gguf.py LlamaModel.permute, llama.cpp src/llama-quant.cpp llama_tensor_get_type
- [x] E2 (2026-11-19 10:50: models/llama3/gguf.py reader + reference_gguf.py; 3B f16 MPS greedy text = llama.cpp's on the same file, 48 tokens) Reference: GGUF reader (numpy, no copies: mmap), Q8_0 dequant, undo the Q/K permutation, the shared
  torch R.forward / R.greedy in f64 and f16; checked against llama.cpp's own greedy tokens on the same file
  - Search online first: gguf-py dequantize, llama.cpp llama-cli / llama-simple greedy (temp 0) reproducibility, transformers GGUF loading (integrations/ggml.py: reverse permute)
- [x] E3 (2026-11-19 11:05: research report (llama.cpp b12125 = upstream for these kernels; Q8_0 decode N_R0 2 x N_SG 4, few-row MMA, mul_mm 64x32, tensor matmul2d only on A19/A20/M5 = on our iPhone; no QKV / gate-up fusion; MLX keeps Q8_0 as affine g32 bias -128 d; Magnitude = the only non-llama.cpp GGUF engine) -> plan doc design: BITS 80 on the q8 kernels, planar repack) Study for the port: what the MLX 8-bit port gives vs new (no bias, group 32, interleaved 34-byte blocks or a
  fold-time planar repack, signed int8 straight into MMA fragments)
  - Search online first: llama.cpp ggml-metal.metal kernel_mul_mv_q8_0_f32 / mul_mv_ext / kernel_mul_mm dequantize_q8_0, MLX gguf_quants.cpp (Q8_0 -> affine group 32), llama.cpp ARM repack (ggml-cpu/repack.cpp) for planar layouts
- [x] E4 (2026-11-19 10:55: perfdb DEFAULT_META Llama-3.1-8B-Instruct-Q8_0 / Llama-3.2-3B-Instruct-Q8_0) Important shapes: the MLX 8-bit port's cases (8B Mac prefill 16-2048, decode C to 16384; 3B iPhone prefill
  16-2048, decode C to 8192); perfdb DEFAULT_META entries
  - Search online first: bench/perfdb.py DEFAULT_META (8-bit entries), llama-bench pp / tg defaults
- [x] E5 (2026-11-19 11:10: q8_0_3b_* + q8_0_8b_* (8B 15 min): torch f16 tokens = the f64 argmax at every position (3B medium: 1 near-tie flip, gap 0.0037; 8B min gap 0.0028)) Golden data: goldens.py --format q8_0 (float64 on the exact dequantized weights + torch f16), 8B + 3B
  - Search online first: docs/correctness-testing.md "Model-level 8-bit rules", models/llama3/goldens.py
- [x] E6 (2026-11-19 11:40: llama.cpp rows carried over (byte-identical files, same build); gguf_q80_to_mlx.py checkpoints (mlx-lm text = llama.cpp's); Mac MLX 0.32.4 + MLX main recorded; iPhone MLX Swift main recorded (prefill 38.37 / 100.92 / 354.52 / 1387.84, decode 34.42 / 35.51 / 38.75, C=8192 killed); Mac MLX rows to re-check (a research agent's 8B scan overlapped the first run); 12:01 Mac MLX main decode re-measured in 3 interleaved rounds: 25.63 / 26.07 / 27.81 / 33.11) Baselines on these exact files: llama.cpp (native; Mac + iPhone), MLX / MLX Swift on the same weights
  (GGUF Q8_0 = MLX affine group 32, bias 0: exact) if its loader keeps them quantized; Core AI has no GGUF path
  - Search online first: mlx gguf loading (mx.load .gguf, gguf_quants.cpp), mlx-lm / mlx-swift-lm GGUF support, llama.cpp latest Metal changes for q8_0 (PRs since b12125)
- [x] E7 (2026-11-19 11:20: dequant_q80 op CPU + GPU (tests pass), model.py sizes 8b-q8_0 / 3b-q8_0 (GGUF map, fold_checkpoint_gguf: planar repack + Q/K un-permute, qb "q80"); fold 3B 3.5 GB / 8B 8.3 GB; 8B basic graph = the goldens) Basic implementation: dequant_q8_0 op (CPU + GPU, exact f16), the basic graph through it; op tests
  - Search online first: lokinfer dequant_q8 op + tests, ggml dequantize_row_q8_0
- [x] E8 (2026-11-19 11:30: Mac tests/models/test_llama3_q80.py 8 passed (basic + opt greedy = the goldens, logit bounds, certified-head token-io); iPhone 3B bench verify short identical, medium = the goldens\' near-tie at token 1) E2E model test vs the goldens (Mac 8B basic + opt; iPhone 3B through bench_llama3_iphone verify)
  - Search online first: tests/models/test_llama3_q4.py
- [x] E9 (2026-11-19: plan doc Design: the MLX 8-bit opt graph op for op with *_q80_opt, RoPE + KV write in the attention prologue (the 4-bit port's attention_rope_kv_opt), certified Q8_0 head) Fusion plan: the 8-bit opt graph op for op with Q8_0 ops (same fold), certified Q8_0 head
  - Search online first: docs/impl-notes/llama3-q8-port-plan.md B9, llama.cpp mul_mv_q8_0 fusion (rms_norm + mul_mv PRs)
- [x] E10 (2026-11-19 11:10: BITS 80 on every q8 kernel (GEMV, rms GEMV, few-row, steel loaders + split-K, tensor plain / gu / small / shared, embedding, cert rescore), *_q80_opt ops, f16.q80_* settings; tests/kernels/test_q80_gpu.py 627 passed on the Mac and the iPhone at the first run) Fused kernels implemented + tested (GEMV, few-row, steel loader, iPhone tensor loader, staged / gate-up
  kernels, embedding, head)
  - Search online first: tests/kernels/test_q8_gpu.py, docs/optimization-diaries/kernel-q8-gemm-gemv.md
- [x] E11 (2026-11-19 11:40: iPhone: lk_f16t_gemv_q80_nax (few-row tensor GEMV, 32 int8 per lane) prefill 16 42.11 -> 33.08 (MLX Swift main 38.37); gate-up paired SwiGLU, half dequant, 64x64 tiles: 128 98.2 -> 92.0, 512 355.6 -> 337.5 (runtime_options.json iphone-gpu); Mac: dense head (certified slower at C=4096: 27.53 vs 25.72), iPhone: certified head (31.79 vs 32.59), model.q80_cert_head per device) First kernel optimization pass
  - Search online first: docs/model-inference-optimization-guide.txt, prof-lokinfer, llama.cpp q8_0 Metal tile shapes (N_R0_Q8_0, N_SG_Q8_0)
- [x] E12 (2026-11-19 12:05: runtime_options.json iphone-gpu f16.q80_* + model.q80_cert_head (model-level keys "model.*", skipped by the runtime validation); iPhone decode GEMV shapes: 8x1 kept (4x2 / 4x4 / 2x4 / 8x2 no better)) First model optimization pass (runtime options per device)
  - Search online first: models/llama3/runtime_options.json, docs/autotuning.md
- [x] E13 (2026-11-19 12:05: all 16 cases recorded for lokinfer + every baseline; perf/pages.json main page -> the Q8_0 models; perfdb now syncs DEFAULT_META into results.json meta on every save (every Llama model since the f16 port had been missing its meta)) Benchmarks on the dashboard (both devices, with the baselines)
  - Search online first: bench/perfdb.py DEFAULT_META
- [x] E14 (2026-11-19 12:08: prof-lokinfer on the iPhone: decode GEMVs 110-117 GB/s (= the 112 GB/s peak), prefill GEMMs 8.6-8.8 TF/s (95-97 % of 9.0); Mac decode 345 GB/s (95 % of 363.6); attention the only kernel off its ceiling (~0.4 ms of 31.8)) Kernel optimization to the best
  - Search online first: per kernel: llama.cpp q8_0 Metal kernels, MLX qmv / qmm group 32, MLX main quantized_nax.h
- [x] E15 (2026-11-19 12:05: ahead of the fastest baseline on all 16: Mac prefill 37.22 / 231.29 / 845.04 / 4092.29 vs llama.cpp 52.63 / 241.14 / 1003.11 / 4533.83, decode 23.62 / 23.19 / 25.72 / 30.24 vs MLX main 25.63 / 26.07 / 27.81 / 33.11; iPhone prefill 33.14 / 91.92 / 337.47 / 1351.92 vs MLX Swift main 38.37 / 100.92 / 354.52 / 1387.84, decode 30.69 / 31.78 / 35.11 / 39.38 vs llama.cpp 32.48 / 33.33 / 36.59 / 40.81) Model optimization until lokinfer beats the fastest baseline on every case
  - Search online first: docs/impl-notes/beating-llama-cpp.md, the Llama 8-bit / 4-bit diaries
- [x] E16 (2026-11-19 14:20: regressions passed (iPhone 2354, Mac), docs final: llama3-q8_0.md, diaries, gemm.md, README, details docs, dashboard; 12:10: regression tests running (q8 / q4 / q80 kernels Mac + iPhone, 8B Q8_0 model tests)) Final doc sweep: docs/models/llama3-q8_0.md, diaries (model + kernel), details docs, dashboard main page

## Status

- **v0.0.2 tagged (2026-11-14, local)**: Qwen3-ASR phases 1 + 2, after the full test (docs/how-to-full-lokinfer-test.txt);
  snapshot perf/tags/v0.0.2.json (the dashboard compares with it).
- **v0.0.1 complete (2026-11-03)**, published at https://github.com/lariaus/lokinfer (tag `v0.0.1`, which includes the
  dependency-build fix: dev targets skipped when lokinfer is a dependency, Metal `-O0/-O3` chosen at configure time).
- **Qwen3-ASR-1.7B phase 1 complete (2026-11-07)** — plan `impl-notes/qwen3-asr-port-plan.md` (v3), research
  `impl-notes/research-qwen3-asr.md`, milestones Q0–Q8 below. lokinfer vs the best baseline (geomean over the
  dashboard cases): Mac CPU 2.39×, Mac GPU 1.07×, iPhone CPU 2.02×, iPhone GPU 1.14× (docs/models/qwen3-asr.md).
- **Qwen3-ASR phase 2 — GPU forward-pass performance: complete (2026-11-09 to 2026-11-14)**, section below; ahead of every measured GPU baseline (llama.cpp, MLX, MLX Swift, Core AI, Core ML) in every Qwen GPU case on the Mac and the iPhone. Speech-to-text
  in lokinfer becomes phase 3.

## Goals

1. **(user, 2026-11-02) Kokoro-82M and GPT-2 124M: lokinfer #1 in every configuration** (every device × case on
   the dashboard), never regress. Kokoro is the most important model. Guarded by `tests/perf/test_dashboard_goals.py`;
   any change touching their kernels / runtime is checked on the affected cases before landing.
2. **(user, 2026-11-02)** Other v0.0.1 models (ResNet-18, MobileNetV2, DCGAN G/D, MNIST): within 5-10 % of the best
   baseline, ideally #1.
3. **(user)** Strictly apples to apples (same model, inputs, work and precision as the baselines). f32 for every model
   except Qwen3-ASR-1.7B, which is **f16 on all four devices** (user, 2026-11-05), for lokinfer and every baseline.
4. **(user, 2026-11-05) Qwen3-ASR-1.7B phase 1: not to beat anything** — golden reference data, a basic and a
   slightly optimized lokinfer version, baselines on all four devices, on the dashboard as the first model, to measure
   the gap. Not a goal model for the "#1 everywhere" guard.

## Done in v0.0.1 (summary)

- Core stack: MLIR-like IR, verifier at load and after every pass, compiler pipeline (dce, bufferize, plan-memory,
  hoist-init), runtime (CPU thread pool, Metal 4 GPU context with in-flight segments, thread-safe), Python + C++ APIs,
  save / load (`.lkm`), remote executor (LokiHost on the iPhone), profiling tools (prof-lokinfer, kbench), perf
  dashboard with locks and perfdb.
- Models (f32, Mac CPU / Mac GPU / iPhone CPU / iPhone GPU): Kokoro-82M (fused CPU, Winograd / SME2; GPU end to end),
  GPT-2 124M (prefill, decode, chunked generation), ResNet-18, MobileNetV2, DCGAN G / D, MNIST MLP. Kokoro and GPT-2
  #1 in every dashboard configuration (113 / 120 configurations overall).
- Kokoro end-to-end quality validated against english-practice's Python path on 225 texts (Mac GPU and iOS GPU:
  difference test PASS, the user's listening approval); `tests/e2e/kokoro/`.
- Public release scrub: machine-local values in the git-ignored `lokinfer.local.json` (`docs/benchmarking.md` "Local
  configuration").

## Deferred (user, 2026-11-03)

- CPU items moved to [todo-lower-priority.md](todo-lower-priority.md) (L2, iPhone CPU small convnets) on 2026-11-14.
- [~] iPhone GPU fixed per-call latency on small models vs MLX Swift (deferred by the user 2026-11-03; GPU, so it stays
  here).

## iPhone unavailable (user, 2026-11-06 18:05: "I'm taking back the iphone") — `/tmp/lokinfer-phone-disabled`; remove it only when the user says
Left for the phone (2026-11-06): **all done the same night** (21:39–23:02, docs/worklog.md): every lokinfer row
re-measured from "nominal" with `--cool-to`, llama.cpp CPU e2e 300 s (221 s), the iPhone kernel bench rows, the
Kokoro / other baseline data pushed back (kokoro.pte, kokoro-v1_0.safetensors, cases/*.kkc, other/*), and (23:11) the
iPhone CPU kernel timing table. The `kSmeMinM` A/B was done 2026-11-07 (16 -> 5).

### Earlier (user, 2026-11-05 16:00)
Needs iPhone validation once it's back (focused runs, not sweeps): Q5 fused-kernel tests on the phone
(`test_f16_fused_{cpu,gpu}.py --device=iphone`, after `scripts/ios_deploy.sh`); then Q4 model tests on the optimized
variant on the phone (device tensors for the KV cache); the llama.cpp iPhone timings (Q6); re-push of the old iPhone
baseline data.

## Qwen3-ASR-1.7B — phase 1: measure the gap (plan: `impl-notes/qwen3-asr-port-plan.md`, draft v3)

### Q0 — Precision gate and reproduction (no kernel code)
- [x] (2026-11-05: `manual_generate` == HF `generate()` token for token on CPU f32 and MPS f16, chunked prefill
  (chunks of 37) == unchunked; `split_long` is a copy of qwen-asr 0.0.6's 100 ms-window rule) `models/qwen3_asr/reference.py`: pinned HF revision; `prepare(audio)` = the caller contract (chunked features
  `[n, 128, 100]`, `n_audio`, prompt ids) checked against the processor; `manual_generate` (chunked prefill ≤ 2048 +
  T=1 loop) asserted equal to `generate()` on CPU f32 and MPS f16; `split_long` (qwen-asr's rule, 30 min case)
- [x] (2026-11-05: test-clean sha256 pinned; s2 2.45 s, s5 5.53, s10 10.09, s30 29.48, s60 59.01, s111 111.95, s300
  300.16 (one speaker each, all different below 300 s); test-clean has only ~8 min per speaker, so s1200 (1199.80 s,
  3 speakers) and s1800 (1800.88 s, 4 speakers) chain speakers back to back) `models/qwen3_asr/clips.py` + committed `clips.json`: LibriSpeech test-clean (sha256, cache), clips 2 / 5 / 10 /
  30 / 60 / 111 / 300 s + 1200 s + 30 min (Mac) from consecutive utterances of one speaker — first confirm a speaker
  with ≥ 30 min exists (else test-other / dev-clean); edge clips 0.3 s, 1.00 s, 8.00 s, 8.08 s, silence, noise, tone
- [x] (2026-11-05, **passed**, `docs/models/qwen3-asr.md`: f16 logit error ≈ 1e-3 (bf16 ≈ 1e-2), no non-finite
  value, max activation 14,896 (4.4× under 65504), transcripts = G-true on 13 / 14 clips, the 14th a comma at a
  0.004 near-tie) Precision gate (`bench/research/qwen3asr/precision_gate.py`): f64 G-true + G-f16w, f32, f16 MPS, bf16 MPS, f16
  CPU if supported — per-stage error, max |activation| per layer, transcripts, NaN / inf. Exit: f16 transcripts =
  G-true, max activation < 32768, no NaN; else stop and report to the user
- [x] App-path reference timings (MPS f16) per clip: `docs/models/qwen3-asr.md` (indicative, Mac busy)

### Q1 — Golden reference data
- [x] (verified 2026-11-06: `~/.cache/lokinfer/qwen3asr/ref/` holds g_true / g_f16w / torch_f16 / inputs .npz for all
  15 cases s2..s1200 + 7 edge clips, capture2.log CAPTURE_RC=0) (code written: `reference.capture` + `python -m models.qwen3_asr.reference`; one teacher-forced forward per
  case and variant, tokens = the gate-verified f32 transcript) Capture per case into `~/.cache/lokinfer/qwen3asr/ref/`: G-f16w stages (convs, conv_out + pos, layers 0 / 11 /
  23, ln_post, projector; LM layers 0 / 13 / 27, final norm, last-row logits), G-true greedy tokens + teacher-forced
  logits at every generated position, torch f16 (MPS) values of the same stages (the calibration); ≤ 300 s in f64,
  1200 s vs an f32 reference

### Q2 — f16 basic kernels (the oracle), CPU and GPU
- [x] Op contract `docs/impl-notes/qwen3-asr-f16-kernels.md` (same signature on both devices; `audio_cnn` = the conv
  front end chunk by chunk; `add_pos_prefix` keeps the first N_a rows; one `attention_gqa` for prefill and decode)
  and the scaffold (files wired into CMake / registry / ops, builds)
- [x] CPU ops `python/lokinfer/ops/f16.py`, GPU ops `ops/f16_gpu.py`; `tests/kernels/test_f16_basic_{cpu,gpu}.py` vs f64 torch (real + odd
  shapes, chunk / window boundaries, f16-rounding tolerances stated per kernel) (verified 2026-11-06: all four files
  exist; 97 CPU / 145 GPU tests green per the two items below)
- [x] (2026-11-05: the 18 contract ops as `<name>_f16_cpu`, ops `lk.ops.f16.<name>`; `tests/kernels/test_f16_basic_cpu.py` 97 passed on the Mac and 97 on the iPhone (`--device=iphone`), whole `tests/kernels` 877 passed on the Mac; casts / GEMV not separate ops per the contract: `audio_cnn` takes f32 features, `lm_head_last` returns f32, `gemm` covers M = 1) CPU `kernels/cpu/f16_basic.cpp`: casts, conv2d 3×3 s2 + bias + GELU(erf) (per chunk, NHWC), GEMM (+bias),
  GEMV, LM-head last row → f32, GELU(erf), LayerNorm, RMSNorm, per-head RMSNorm, RoPE (takes `pos`), add /
  add-clamp, SiLU·mul, per-chunk positions, embedding, audio scatter (j-th pad ← row j), windowed attention,
  causal GQA attention over the cache, KV write, GQA decode attention — attention always streaming (no `[T, P]`
  score matrix)
- [x] GPU `kernels/gpu/f16_basic.metal` + `f16_gpu.cpp`: the same list (all 18 contract ops as `<name>_f16_gpu`, ops in
  `ops/f16_gpu.py`; `tests/kernels/test_f16_basic_gpu.py` 145 tests green on the Mac GPU and the iPhone GPU,
  2026-11-05; tolerances = f16 rounding + a stated, measured float32 term per op). RoPE: float angle
  `float(pos + i) * float(inv_freq)` like HF's own f32 rotary path (also inside the f64 golden), cos / sin of it
  accurate (Cody-Waite). Speed (Mac, indicative): 16x16-tiled GEMM ~0.9 TFLOP/s, audio_cnn ~8.5 ms per chunk
- [x] Kernel tests green on Mac CPU / GPU and on the iPhone (`pytest --device=iphone`) (verified 2026-11-06:
  test_f16_basic_cpu 97/97 Mac + iPhone, test_f16_basic_gpu 145 Mac GPU + iPhone GPU, recorded above)

- [x] **Compiler bug (found by the Q2 CPU agent, fixed 2026-11-05)**: returning a persistent buffer from exec made
  bufferize replace the state by a fresh output alloc each call, so that cache lost its contents every call (the
  "first 16 bytes zeroed" = row 0 of a 4-wide f32 cache). Now a compile error ("persistent buffers can't be graph
  outputs: return a copy"); lit `tests/lit/bufferize/persistent_return_rejected.lkir`; lit 24/24, Python API +
  f16 CPU kernel tests 211 passed

### Q3 — Basic graphs
- [x] `fold_weights` (2026-11-05): layouts verified against HF — a torch emulation of the `audio_cnn` +
  `add_pos_prefix` contract with the folded weights matches HF's encoder layer-0 input to 3.8e-5 (s10, e_window1,
  e_short)
- [x] (2026-11-05) Folded f16 weights straight from the safetensors, one tensor at a time (`fold_checkpoint`,
  14 s, 708 tensors, 2.038 B params, 4.08 GB in `~/.cache/lokinfer/qwen3asr/weights_f16/`), memory-mapped by
  `load_weights` (file-backed: no copy for CPU graphs)
- [x] (2026-11-05: basic + opt graphs, CPU and GPU; caller-owned mutable KV cache; `debug_layers` per-layer outputs)
  `models/qwen3_asr/model.py`:
  `build_encoder` (features f32[n, 128, 100] + n_audio i64[1] → audio f16[N_a, 2048]; `dim.read`; CNN chunk loop),
  `build_generate` (ids + audio + pos → last-row logits f32; persistent f16 KV caches, `cap` 6,656 default / 25,600
  Mac; T ≤ 2048 per call), `transcribe` (the contract's loop), `save_models`; CPU and GPU graphs run every case on
  the Mac, save / load round trip
- [x] Remote executor split transport (user, 2026-11-06: "the original weights should be stored on the iPhone, without
  losing perf"): HELLO feature `split_models`, message LOAD_MODEL_SPLIT (16). The client splits a .lkm into its
  skeleton (header + metadata) and one blob per constant (sha256 each, `_C.lkm_constant_ranges`); only missing blobs
  go up; the server maps each constant's blob file (`readModelSplit`: page-aligned, zero-copy, as readModelFile).
  A weight on the device is never sent again, whatever graph uses it (Qwen's CPU and GPU graphs share theirs; a
  graph / kernel change re-sends only the skeleton). Also fixed: a whole-model upload could never exceed the 2 GiB
  frame limit, and macOS rejects single socket sends >= 2 GiB (EINVAL): sends now go in 1 GiB pieces.
  tests/python/test_remote.py::test_split_model_weights_cached (Mac serve + iPhone). Qwen3-ASR on the iPhone:
  default tier 20/20 (CPU + GPU), 6 min incl. the first upload
- [x] ios_deploy.sh watchdog killed a healthy LokiHost mid-test (2026-11-06, iPhone slow tier: broken pipe): the
  `devicectl --console` connection dropped (CoreDevice "The connection was invalidated") while the app kept
  running, and the watchdog relaunched it with --terminate-existing. It now relaunches only once
  `devicectl device info processes` no longer lists LokiHost
- [x] iPhone GPU timeout on long prefills (Qwen3-ASR 111 s, T = 1473: "GPU timeout", then LokiHost kept failing):
  no single kernel was long (max 15.7 ms); ~76 dispatches per command buffer (params ring) = ~0.6 s of GPU work.
  GPU work budget per command buffer (docs/runtime.md). Forcing tiny budgets on the Mac exposed a real runtime race:
  the hazard tracker trusted a fresh segment that already held the previous kernel's later dispatches (mid-kernel
  commit); the first kernel of a segment now always gets a barrier. Mac: Qwen GPU slow tier with a 10 GFLOP budget
  28/28, full suites green, GPT-2 decode unchanged (2.06 ms)
- [x] iPhone GPU prefill is ~3.4x MLX Swift's (30 s: 497 vs ~145 ms): MLX uses the A-series GPU's f16 matrix units,
  our steel GEMMs didn't. **Done 2026-11-07 (gpu-gemm agent)**: Metal 4 tensor-op (`matmul2d`) f16 GEMMs for M > 1
  (`kernels/gpu/f16_tensor.metal`, docs/kernels/gemm.md "f16 tensor-op GEMM"), all fused epilogues kept, on by default
  on Apple10+ GPUs (`kTensorGemmDefault`, flavour "_nax" = MLX's fragment layout, 64x128 tiles); the M2 Max keeps
  steel (tensor ops are slower there). Validated on the phone: kernel tests --run-slow (layout-agnostic 193 passed,
  "_nax" GEMM family 138 passed), Qwen model tests --run-slow CPU + GPU 56 passed with each flavour, + GPU 28 passed
  with the final tile rule; transcripts golden. Recorded (iPhone GPU, from nominal): prefill 30 s 489 → 151.6 ms,
  300 s 5,267 → 1,955 (MLX 146 / 1,993), enc 30 s 161 → 59.4 (MLX 98.2), e2e 30 s 3,341 → 2,933 (MLX 2,941);
  docs/models/qwen3-asr.md "On the iPhone".
  - Left: prefill 2 s (40.2 vs MLX 35.9 ms) and 30 / 60 s (+4 %); e2e 111 s / 300 s are decode-bound (llama.cpp Metal
    ahead there). Ideas: split-K for small-M / large-K (MLX uses it for K >= 3 max(M, N)), a fused-epilogue cost check
    on fc1 (GELU: 5.5 vs 8 TF/s), 128x128 vs 64x128 per shape on the encoder (enc o M = 3900 [1024x1024] 1.24 vs
    3.15 ms in one noisy kernel-bench run).
- [x] Remote executor leaked every client's models and device tensors (one Session for the app's lifetime): on the
  phone a test run + a bench session accumulated Qwen executables (activation arenas of hundreds of MB each) and the
  GPU started timing out even on tiny calls. They are now freed when the client disconnects (ids are never reused;
  the blob store stays)
- [x] GPU memory kept after a model was freed (2026-11-06): `gpu_allocated` stayed 4.3 GB on the phone with 0 models
  after a GPU session, because residency-set removals were only committed at the next encode. `GpuContext::trim()`
  now commits them (server: on disconnect and FREE_TENSOR); Mac repro: 3.57 GB -> 11 MB after the disconnect
- [x] Remote executor `clear_blobs` message (server.cpp, remote.py): old blobs (whole models, superseded weights)
  can be removed from the phone (2026-11-06: BLOBS message, see "Iteration speed") (2026-11-06: not implemented, no `clear_blobs` in the code)

- [x] **Mutable inputs (user, 2026-11-05; plan decision 12)**: the KV cache is a caller-owned mutable input
  `kv f16[28, 2, P, 1024]` (P = the caller's capacity: `kv_cache(cap, device)`; iPhone max 6,656 = one 5 min pass,
  Mac 25,600 = one 20 min pass), not model-owned state. IR `%x: buffer<...> mutable` (`Region::mutableArgs`; text +
  `.lkm` v2, v1 still read); Python `lk.MutableType`; verifier: an `inout` operand must be a mutable input or
  persistent state (traced back through init for hoisted state), neither may be returned; runtime / Python refuse
  any binding that would copy (strided, read-only, wrong dtype, unwrappable GPU memory) and overlapping inputs.
  Found while doing it: **`inout` on an ordinary tensor input silently mutated the caller's array** (now a verify
  error) and strided buffer inputs were silently copied (writes lost). lit 27/27 (3 new), C++ unit tests pass;
  `build_generate` / `transcribe` / the Q4 tests use it
- [x] Remote executor device tensors (alloc / write / read / free, RUN2 binds them in place; mutable args never run
  on a copy; transparent `--device=iphone` path for tests) — agent, 2026-11-05. Built: protocol messages 12-15 +
  RUN2 input kind 3 + HELLO feature "device_tensors" (server.h, server.cpp), MEMORY reports live device tensors,
  `RemoteDevice.alloc_tensor / write_tensor / read_tensor / free_tensor` + `DeviceTensor`, conftest transparent
  path; fuzz cases + budget / churn test (C++ `[remote]` 6/6), tests/python/test_remote.py 13/13 (f32 rows, f16 CPU
  and GPU caches accumulating across RUN2 calls, mutable-inline refusals, transparent path) on Mac serve (12 + 1
  Mac-only skip with `--device=serve`) and on the iPhone 18 Pro Max (`--device=iphone`: 12 passed, 1 Mac-only skip;
  on-device Catch2 71/71 incl. the new fuzz cases)

- [x] **GPU errors were silent after the first commit** (found 2026-11-05 on Qwen3-ASR long passes: zeros returned
  as success): the reused `MTL4::CommitOptions` delivered feedback once. Fixed with fresh options per commit + the
  sentinel (docs/runtime.md, "GPU failures"); latency +0.01 ms/call. Unit 71/71, Python/kernels/GPT-2/Kokoro/e2e
  1311 passed. Also fixed: test_remote's `import conftest` resolved to tests/models/conftest.py in a mixed run.
  iPhone: redeploy + device suite deferred (phone disconnected)

### Q4 — Model correctness on 4 devices (optimized variant only — user, 2026-11-05)
Basic kernels are proven by their op tests (Q2); the model E2E tests run on `variant="opt"` only (they skip until Q5).
- [x] First full run on the basic graphs (stopped when the rule was set): transcripts 13/13 CPU + 13/13 GPU, encoder +
  prefill 15/15 CPU incl. the 20 min pass, 14/15 GPU; failing: long teacher-forced s300 / s1200 (CPU), s300 (GPU),
  GPU e_window1 encoder — the per-position "2× torch f16" bound may be too tight; re-check on opt with details
  (verified 2026-11-06: re-checked on opt — failures were the references' RoPE rounding (item below), all tiers pass
  Mac CPU + GPU, iPhone default 20/20 + slow 28/28 CPU + GPU)
- [x] (verified 2026-11-06: golden data captured, test file uses it — DEFAULT / SLOW / long cases incl. edge clips +
  isfinite checks; passes on all 4 devices) (written 2026-11-05, waits for the golden data) `tests/models/test_qwen3_asr.py`: stages vs G-f16w within 2× torch f16's error; transcripts = G-true by the
  full greedy loop on clips ≤ 111 s; 300 s / 1200 s teacher-forced (logits at 16 sampled positions); edge clips (no
  NaN / inf, transcript = G-true); `.lkm` weights f16 on disk
- [x] Test tiers (user, 2026-11-05: the full Qwen3-ASR model tests take ~1-1.5 h on the basic CPU kernels):
  `--run-slow` / `--run-long` in tests/conftest.py; default tier ~1-2 min per device; docs/correctness-testing.md
- [x] Correctness rules reworked (2026-11-06, docs/correctness-testing.md "Model-level f16 rules"): RMS ≤ 2x + max
  ≤ 4x torch f16 on the encoder output and every prompt row's lm_norm; logits checked by argmax (near-tie rule),
  per-row RMS ≤ 4x, pooled RMS ≤ 2x. The old "max ≤ 2x" failed equally precise CPU variants by rounding luck; fault
  injection (bf16-level weight noise, RoPE θ +1 %) shows the new rules catch real errors. All tiers pass on the Mac
  (60/60, CPU + GPU); iPhone default tier 20/20
- [x] (verified 2026-11-06: iPhone default 20/20 + slow 28/28 on CPU and GPU; 300 s peaks below, all < 5.5 GB; the
  memory numbers are only here, not yet in docs/models/qwen3-asr.md) iPhone CPU + GPU via `--device=iphone`; memory high-water on the 300 s case recorded, must be < 5.5 GB (else
  lower the iPhone `cap`). CPU e2e 300 s measured 2026-11-06 (fresh LokiHost, one bench session): resident peak
  4.69 GB (incl. the mmapped weights), phys_footprint peak 0.86 GB -> within budget. GPU e2e 300 s (fresh LokiHost): resident peak 0.28 GB, footprint
  peak 0.26 GB (Metal's no-copy weight wraps are not in either); gpu_allocated after: 0.38 GB with 0 models (the
  storage pool's bounded cache)

- [x] Long-context checks: the "2× torch f16" failures were the REFERENCES' fault, not lokinfer's (user asked to
  investigate before changing the rule): `.to(float16)` rounded RoPE's inv_freq in G-f16w and in the torch f16
  calibration (angles off by up to 3 rad at 17k); lokinfer is closer to f32 than torch at every layer
  (docs/models/qwen3-asr.md "Long-context accuracy"). Fixed `load_model` (buffers exact); recapturing G-f16w + torch
  f16, then rerun the long checks with the unchanged 2× rule. **Done 2026-11-05**: recaptured; all tiers (default +
  slow + long) on the optimized variant pass, Mac CPU 30/30 (8.5 min) and Mac GPU 30/30 (58 s), incl. the 20 min pass
  and both teacher-forced long checks, with the 2× rule unchanged. Q4 Mac done; iPhone deferred (disconnected)

### Q5 — Slightly optimized version (basic + obvious fusions)
- [x] Op contract `docs/impl-notes/qwen3-asr-f16-opt-kernels.md` (fused GEMM epilogues: bias+GELU, SwiGLU, residual
  add, bias+add+clamp; QK-norm + RoPE + KV write; packed-QKV window attention; flash GQA; fast LM-head GEMV), scaffold
  (`kernels/cpu/f16_fused.cpp`, `kernels/gpu/f16_fused.metal`), graph `variant="opt"` written (`_encoder_opt`,
  `_lm_layer_opt`; enabled by adding "opt" to `M.VARIANTS` once the kernels pass), concatenated weights folded to disk
  (`fold_opt`: 2.03 GB, memory-mapped, 3 s) — CPU and GPU kernel agents running
- [x] (closed 2026-11-07: the last two dropped by decision, see below) Concatenated QKV / gate-up weights; fused add + RMSNorm, QK-norm + RoPE + KV write, SwiGLU epilogue, bias +
  GELU(erf) epilogues, positions folded into `conv_out`; `tests/kernels/test_f16_fused.py` vs the basic kernels and
  f64 torch (2026-11-06: concat weights, epilogues, QK-norm+RoPE+KV, tests `test_f16_fused_{cpu,gpu}.py` done; still
  missing: positions not folded into `conv_out` (basic `add_pos_prefix` reused), no fused add + RMSNorm (rmsnorm+GEMM
  fused instead) — tick if those are dropped by decision). **Dropped, 2026-11-07** (user: "finish phase 1"): the
  per-kernel profiles show both are moot — the residual add lives in the GEMM epilogue (`gemm_add`) and the RMSNorm
  in the next GEMM (`rmsnorm_gemm*`), so no standalone add / RMSNorm is left in the layers (the final norm: 0.0–0.1 %
  of a call); `add_pos_prefix` is 0.013–0.017 ms, 0.0 % of the encoder on every device.
- [x] GEMM / GEMV per device: GPU MPS f16 GEMM + `gemv4`-style f16 GEMV; Mac CPU NEON FMLAL tiles + K-split GEMV;
  iPhone CPU SME2 FMOPA f16 path in `sme2_gemm` + the same GEMV (verified 2026-11-06: steel f16 GEMM kept after MPS
  A/B + f16 GEMV in f16_fused.metal, FMLAL tiles + K-split GEMV in f16_fused.cpp, FMOPA f16 in f16_sme2.cpp; iPhone
  CPU validation / `kSmeMinM` A/B tracked in the CPU opt kernels item)
- [x] Attention: half flash attention with f32 online softmax (encoder windows, LM prefill GQA hd 128), key-split
  GQA decode (any `cap`); CPU per-head NEON; encoder conv2d as im2col + f16 GEMM (verified 2026-11-06: GPU simdgroup
  flash + key-split decode + im2col conv (qwen3-asr.md "Q5 GPU kernels"); CPU flash core with online f32 softmax +
  FMLAL blocks in f16_fused.cpp, `audio_cnn_opt` im2col)
- [x] GPU opt kernels (agent, 2026-11-05): all 12 contract ops `<name>_opt_f16_gpu` in kernels/gpu/f16_fused.metal +
  f16_gpu.cpp (steel f16 GEMM 64x64x32 with fused epilogues / SwiGLU, f16 GEMV for M = 1, simdgroup flash attention
  with half K / V fragments + float softmax, key-split GQA decode, qknorm+RoPE+KV write, im2col conv); MPS vs steel
  measured (steel kept). tests/kernels/test_f16_fused_gpu.py 152/152 on the Mac and on the iPhone (default + slow).
  Speedups in docs/models/qwen3-asr.md "Q5 GPU kernels" (bench/kernels/bench_f16_fused_gpu.py): Mac complete;
  **needs iPhone validation**: the iPhone bench rows past the encoder o_proj (fc1, fc2, lm_head, qknorm, attention,
  audio_cnn) — the phone was taken mid-run (2026-11-06 22:20: done, docs/models/qwen3-asr.md "Q5 GPU kernels"; the iPhone bench
  skips the longest cases: decode pos 20000, prefill pos 13570, window S=15600) (2026-11-06: tests done on iPhone; those iPhone bench rows are still "-"
  in qwen3-asr.md)
- [x] `variant="opt"` passes Q4's model tests on 4 devices; speedup vs basic recorded per case kind (2026-11-06: Mac,
  docs/models/qwen3-asr.md "Fused vs basic"; basic rows for every case ≤ 300 s on the dashboard) (2026-11-06: tests
  pass on 4 devices; missing: model-level basic vs opt speedup per case kind — only per-kernel speedups recorded, no
  `lokinfer basic` rows)
- [x] Side measurement: Mac CPU `BFMMLA` (bf16) vs `FMLAL` (f16) tile throughput, recorded (no change now):
  FMLAL 4x16 tile 793 GFLOP/s on 8 P cores vs BFMMLA 396 (docs/models/qwen3-asr.md "Q5 CPU kernels")
- [x] CPU opt kernels (`kernels/cpu/f16_fused.cpp` + `f16_sme2.cpp`, `tests/kernels/test_f16_fused_cpu.py`, all 12 ops
  of the opt contract): Mac default + slow tiers green, speedups vs basic recorded (Mac); **needs iPhone validation**
  (phone taken 2026-11-05): default tier passed once on the phone, but the slow tier, the iPhone timing table, the
  SME2-vs-NEON A/B for `kSmeMinM` and one unreproduced phone hang (`test_audio_cnn_opt[3]`, first run) are open
  (2026-11-06: no evidence yet of test_f16_fused_cpu slow tier on iPhone; qwen3-asr.md still lists all four as open)
  2026-11-06 17:10: **slow tier on the iPhone: 106 passed, 2 skipped (2:46)**, the audio_cnn cases included, no hang.
  2026-11-06 23:11: the iPhone (and a fresh Mac) kernel timing table, `bench_f16_fused_gpu.py --cpu [--iphone]`
  (qwen3-asr.md "Q5 CPU kernels"). 2026-11-07: `kSmeMinM` SME2-vs-NEON A/B done on the iPhone (one deploy per
  setting): SME2 wins 1.6-4x at every M from 5 to 128 -> kSmeMinM 16 -> 5 (qwen3-asr.md "Q5 CPU kernels")

### Q6 — Baselines (all f16, each verified before timing)
Setup + verification done 2026-11-05 (docs/baselines.md § 8, impl-notes/iphone-baselines.md Qwen3-ASR section).
Verified = greedy transcript of s10 and s30 equal to the f32 CPU reference (`R.manual_generate`). Dashboard timings
are Q7 (shared harness); only indicative timings so far.
- [x] torch eager CPU, torch.compile CPU, torch MPS, torch.compile MPS: `bench/models/bench_qwen3asr_baselines.py`
  (enc / prefill / decode@C / e2e; `--verify`); all four verified token for token. torch CPU f16 = PyTorch's generic
  path, labelled. Open: "n/a: OOM" check of the 1200 s prefill (Q7)
- [x] MLX Python (Mac GPU): `runners/qwen3asr_mlx.py`, mlx 0.32.4 + mlx-audio 0.6.4 in `<baselines>/.venv-mlx`
  (`mlx_python` set), f16 weights `<baselines>/models/qwen3-asr-mlx-f16` (sinusoid table cast too); verified
  token for token
- [x] llama.cpp b12125 (`7d516e25`, patched converter for the `-hf` layout + M-RoPE sections, BLAS off): f16 GGUF +
  mmproj; Mac CPU / Metal verified (mtmd-cli + harness Mac CLI); iPhone CPU / Metal harness `<baselines>/llamacpp-ios/`
  (xcframework with `armv8.6-a+fp16`, BLAS off) verified on the phone. Notes: llama.cpp feeds up to 12 extra padded
  audio tokens (s10 161 vs 149); its activations / norms are f32 (only weights + KV are f16)
- [x] (2026-11-06: all long cases on the dashboard, CPU e2e 300 s 221 s) llama.cpp iPhone indicative / 5 min (`s300`, `n_ctx` ≥ 6,446) runs: the 2026-11-05 attempt was SIGKILLed by
  another session's `ios_deploy.sh` watchdog (`--terminate-existing`; `ios_deploy.sh` does not take the phone lock)
  (2026-11-06: 2-30 s iPhone llama.cpp rows are on the dashboard; s300 still not run)
- [x] MLX Swift (iPhone GPU): mlx-audio-swift @ `927d4e30` (patched: f16 sinusoid table, public submodules),
  mlx-swift 0.33.0, harness `<baselines>/qwen3asr-mlx-swift/` (enc / prefill / decode / e2e separately,
  `MLX_MEMLIMIT_MB=5500 MLX_CACHE_MB=1024`), f16 weights converted on the Mac; verified token for token on the iPhone
  and the Mac CLI; indicative iPhone numbers in iphone-baselines.md
- [x] (verified 2026-11-06: perf/results.json has 14 rows each for llama.cpp Mac CPU / Mac GPU, torch MPS,
  torch.compile CPU) Mac timings left for Q7 (indicative table in baselines.md § 8.3): llama.cpp Mac CPU / Metal (harness CLI
  `<baselines>/llamacpp-ios/llamacpp_asr_mac`, `llama-bench -p T` / `-n 1 -d C-1`, CPU with `-dev none`), torch MPS
  decode / e2e (crop fix landed after its run), torch.compile CPU (its run overlapped another model job). All model
  jobs under `/tmp/lokinfer-bigmodel.lock`
- [x] (verified 2026-11-06: ref_s60 / s111 / s300 / s1200 / s1800p1-2 .json in ~/.cache/lokinfer/qwen3asr/baselines/)
  References for s60 / s111 / s300 (and the f32-reference 1200 s) for the long cases: `prep_qwen3asr.py` /
  `bench_qwen3asr_baselines.ref()` compute them on first use (bounded-memory `R.load_model(torch.float32)`)

- [x] (2026-11-05) Fixed: `scripts/ios_deploy.sh` now takes `/tmp/lokinfer-phone.lock` itself (a deploy relaunches
  LokiHost and kills any app on the phone; one did kill the llama.cpp timing runs) unless `LOKINFER_PHONE_LOCK_HELD=1`
- [x] (2026-11-06 23:00, pushed) Re-push the old iPhone baseline data (Kokoro, `other/` models) before re-running those iPhone baselines: the
  Qwen3-ASR harness install reset the shared app's `Documents/baselines/` (iphone-baselines.md has the push commands);
  the phone now holds ≈ 8.2 GB of Qwen3-ASR baseline model files (2026-11-06: no evidence of the re-push)
- [x] Big-model jobs (anything holding the 4 GB weights) run under `/tmp/lokinfer-bigmodel.lock`, one at a time
  (2026-11-05, after a 15 GB swap episode; docs/benchmarking.md)

### Q7 — lokinfer benchmarks and the dashboard
- [x] (closed 2026-11-07 with the exceptions below, documented in qwen3-asr.md "Fused vs basic") `bench/models/bench_qwen3asr.py`: `lokinfer basic` (all enc / prefill / decode cases, e2e ≤ 300 s) and
  `lokinfer` (every case incl. e2e 1200 s and 30 min on the Mac) on 4 devices; ≥ 30 runs / ≥ 2 s, ≥ 3 runs when a
  run exceeds 10 s. 2026-11-06: `lokinfer fused` done (30 cases Mac CPU / GPU, 25 iPhone CPU / GPU); `lokinfer basic`
  on the Mac for every case ≤ 300 s, CPU enc / prefill / decode 1200 s (prefill 405 s per call vs 48 s fused), GPU
  enc 1200 s. Not timed: GPU decode / prefill 1200 s (basic's GPU attention is not key-split: one dispatch over
  ~15,600 keys hits the macOS GPU timeout; a basic-kernel limit, not fixed: basic is the oracle). iPhone basic (night
  2026-11-06): every case ≤ 30 s on CPU and GPU; longer clips not timed (single-dispatch attention vs the iOS GPU time
  limit)
- [x] perfdb + `perf/results.json` meta: Qwen3-ASR-1.7B first, "f16 on every device"; `perf/index.html`: shown first,
  one column, counted in the top totals (user) (verified 2026-11-06: meta.models lists Qwen first with the f16
  description (bench/perfdb.py); index.html orders by meta, one-col for many-case models, totals over all entries)
- [x] Gap summary + per-kernel profile (30 s case, each device) in `docs/models/qwen3-asr.md` (2026-11-06: "Per-kernel
  profile, 30 s clip", all 4 devices) (2026-11-06: gap tables
  for Mac + iPhone done; missing: the per-kernel profile of the 30 s case per device)
- [x] Kokoro / GPT-2 goal guard still green (`tests/perf/test_dashboard_goals.py`) (verified 2026-11-06: passes)

### Perf (Mac, after the Q7 measurements; user, 2026-11-05: "improve more perf")
- [x] CPU large-M GEMMs on the AMX (Accelerate): `gemmOpt` converts x and W column panels f16 -> f32 (exact) on the
  pool, one multithreaded `cblas_sgemm` per panel, same f32 epilogue (Mac only; SME2 iPhones keep FMOPA). Kernel:
  1.8-2.9x (gate|up T = 2048 139 -> 47.5 ms, LM down T = 401 14.5 -> 6.5). Model, Mac CPU: enc 30 s 732 -> 420 ms,
  prefill 30 s 1772 -> 879, prefill 300 s 19.9 -> 9.5 s, e2e 30 s 5.0 -> 4.1 s (decode-bound). f16 fused CPU
  tests 98/98, Qwen CPU default tier 10/10
- [x] GPU decode GEMV: `kOptGemvGroups` 32 -> 128 (M2 Max). In-model A/B (decode C = 480): 12.74 -> 12.25 (64) ->
  12.14 ms (128); 256: 13.02. N = 2048 GEMVs had 32 threadgroups for 38 GPU cores. The kernel bench reuses its
  weights from the SLC and showed no difference: judge GEMV changes in-model (prof-lokinfer qwen3asr_decode)
- [x] CPU decode GEMV: 1 K-split task per pool thread on the Mac (was 3): o 90 -> 100 GB/s, qkv 103 -> 115, down
  102 -> 107, swiglu 102 -> 105 (microbench, distinct weights > SLC). decode 30 s 35.0 -> 33.3 ms (llama.cpp CPU
  31.7), e2e 30 s 5.0 -> 3.93 s. Tried without gain: 16 weight rows per pass (partial traffic halved), a packed
  [K/8][N][8] linear-stream layout (standalone test 97 vs 95 GB/s). CPU streaming ceiling here ~124 GB/s
- [x] CPU encoder: vectorized GELU epilogue (`erfc4` / `geluErf4` in neon_math.h, Numerical Recipes' erfcc with an
  exact-square split: rel 6.0e-7; 5.7e-7 vs the f32-argument erfc the basic kernels use; tests/unit neon_math) and a
  batched AMX audio CNN on the Mac (conv weights f32 once per call, im2col straight to f32, 4 chunks per sgemm,
  conv_out over all chunks). enc 30 s 400 -> 320 (GELU) -> 281 ms; audio_cnn 160 -> 92.5, fc1 GEMMs 121 -> 70
- [x] CPU large-M GEMMs on BNNS (`BNNSMatMul` f16 x f16 -> f32 on the AMX, f32 accumulation; deprecated API, still
  in the macOS 27 SDK; the convert + sgemm path stays as fallback): no f32 weight copy, 2.3-2.5 TF/s (qkv T = 401
  4.91 -> 2.76 ms, gate|up 14.7 -> 8.28, down 6.49 -> 3.98). prefill 30 s 866 -> 552 ms, enc 30 s 281 -> 238.
  Audio CNN on BNNS too (conv1, K = 9, on the NEON tiles: 86 vs 105 ms; 2 chunks per GEMM, A/B 1/2/4/8 = 83 /
  82 / 86 / 152 ms); conv_out always on BNNS so a chunk's output is the same bit for bit whatever the chunk count
  (test_audio_cnn_opt's exact check caught the M-dependent engine choice). enc 30 s now ~214 ms (from 400)
- [x] CPU GEMV: two column blocks for very wide W (gate|up, 24,576 columns): 103 -> 108 GB/s (4 blocks: 101). Long-
  context CPU decode attention (C = 15,600: 28.9 ms of a 62 ms step, ~62 GB/s): more key splits did not help (2/4/8/16
  tasks per thread 28.9-32.1 ms): per-key compute + memory not overlapped; open
- [x] CPU prefill attention on the AMX (Mac, T >= 64): per (kv head, 64 query rows), key tiles of 256, QKᵀ and PV as
  sgemms (8 concurrent small sgemms: 2.2 TF/s vs ~0.6 for the NEON flash path), online f32 softmax unchanged. prefill
  20 min 83.4 -> 48.3 s, 300 s 8.4 -> 6.5, 111 s 2.2 -> 1.96. All attention tests (incl. slow) pass
- [x] CPU long-context decode attention (Mac, >= 1024 keys): tasks split the keys only and feed every kv head per
  64-key tile (whole 2 KB cache rows read in order instead of 256 B head slices 2 KB apart): attention at C = 15,600
  28.9 -> 22.2 ms; decode 20 min 70.7 -> 63.8 ms, 300 s 42.2 -> 39.9. (A fused in-register V conversion: no gain.)
- [x] CPU timing noise: on 8 pool threads over 8 P cores, any other busy process (the editor's renderer) delays every
  barrier; CPU medians drift 10-15 % above p10 at times. Measured 2026-11-07 (qwen3-asr.md "CPU decode GEMV
  streaming"): 7 pool threads -10 % always (rejected); 2 K-split tasks per thread +1-2 % quiet, -7-9 % with 8 busy
  user-interactive threads (decode 30 s 40.7 -> 37.9 ms); 1-4 busy threads cost nothing (they go to the E-cores).
  Kept 1 task per thread; rule instead: record CPU rows only at a 1-min load average < 2 (+ build lock)
- [x] CPU decode vs llama.cpp CPU (8 threads too): 33.3-34.0 vs 29.8-31.7 ms. llama.cpp's f16 dot products accumulate
  partly in f16 (fewer instructions per weight); ours must accumulate in f32 (contract). 2026-11-07: not the
  accumulation but the access pattern: the M = 1 GEMV now reads 2 W rows × 64 columns per step (2 streams per core,
  16 f32 accumulators; was 8 rows × 8 columns): 104 -> 115.5 GB/s of the 124 GB/s P-core ceiling, bit-identical
  outputs; LM head 4 -> 2 rows per pass (5.6 -> 4.9 ms). In-model A/B: decode 2 s ~33.9 -> ~31.3, 30 s ~36.7 ->
  ~31.1 ms; dashboard (quiet, load 1.9) 29.9 / 30.4 ms (llama.cpp 29.8 / 31.7). Left: llama.cpp's [N, K] dot layout reads ~1-2 % faster still (needs [N, K]
  weights in every prefill path)
- Night of 2026-11-05: the dashboard's short cases (2-30 s, both devices) re-recorded with every change above, display
  asleep (the aerial wallpaper's GPU use made earlier GPU timings noisy: prefill 10 s read 64-86 ms). With the display
  off the Mac also idle-sleeps (`sleep 1`): runs paused for up to ~14 min mid-sweep (perf_counter stops, wall clock
  does not); overnight work now runs under `caffeinate -i -s`. `/tmp/lokinfer-macbench.lock` vanished once while
  held (nothing in the repo deletes it; another session?): lk-lock recreates it, but two holders could then overlap
- [x] **iPhone memory: `fc-thrashing` jetsams** (2026-11-06; addressed 2026-11-07): with the phone short of RAM (free ~0.27 GB, compressor
  ~5.6 GB of other apps), iOS evicts the 4 GB of mmapped weights and re-reads them from flash every decode step
  (~3 s/step instead of 0.1 s), then kills processes (JetsamEvent reason LokiHost, kills `fc-thrashing`). Seen on CPU
  e2e 300 s. Every observed case followed a GPU session whose 4.3 GB of GPU allocations stayed (fixed above, the
  residency trim). 2026-11-07 (memory agent; docs/models/qwen3-asr.md "Memory under pressure"):
  - [x] KV cache sized to the pass: already everywhere (bench: min(MAX_CAP, prompt + max_new rounded up to 1024);
    tests: per case; `transcribe`: prompt + max_new)
  - [x] reproduced on purpose: `bench/models/pressure_qwen3asr_iphone.py` (decode steps timed while a balloon of
    random device tensors fills RAM). CPU graph unpinned: 2.8-10.6 GB of page-ins per 20 steps from the first 0.5 GB
    of balloon, max step 2.1-2.7 s. GPU graph: no page-ins up to 3.5 GB (its weights are resident Metal buffers,
    wired while GPU work runs, not charged to the footprint)
  - [x] pressure reported to the client: MEMORY + `available` (os_proc_available_memory), `pressure` (dispatch
    memory-pressure source), `pressure_events`, `pageins`, `weights_resident` (mincore), system free / file / compressor
    / wired; `RemoteDevice.memory_check()`; the iPhone Qwen bench warns and never records a case under pressure or
    with more page-ins than the weights' size; the test harness warns at connect
  - [x] PIN_MODEL (feature "pin_model"): mlock works on iOS (3.44 GB wired, 0 page-ins under the balloon) but the
    wired pages count in phys_footprint (+3.2 GB against the ~6 GB app limit), so it trades thrashing for jetsam
    risk. Mode "gpu" (a residency set of its own + requestResidency): wired without footprint on the Mac, but on
    the iPhone (2026-11-07 18:47) charged like mlock (+3.2 GB) while stopping the page-ins as well: on iOS any pin
    costs the weights' size in the app budget (CPU e2e 300 s then peaks ~4.3 GB of ~6: fits)
  - [x] (phone) `pressure_qwen3asr_iphone.py --device cpu --pin none gpu` and test_remote.py --device=iphone on
    the final build (2026-11-07 18:47-18:49)
  - [x] (phone, 21:18) A/B `bench_qwen3asr_iphone.py --device cpu --quick --pin none / gpu`, alternating: no cost
    (gpu as fast or faster in each pair); the bench now pins its CPU graphs by default (`--pin auto`); the test
    harness doesn't (headroom). The 46 s e2e 30 s of 19:13 re-checked: 5.1-5.4 s, an artifact of the phone dropping
  - [x] (phone, 21:22-21:40) iPhone per-case table (`measure_qwen3asr_memory.py`, qwen3-asr.md "Memory per case"):
    CPU footprint ≤ 0.64 GB (e2e 300 s, golden), GPU ≤ 0.17 GB; resident up to 4.47 GB (CPU, mapped weights)
  - [x] (phone, 21:50-21:55) Qwen model tests `--device=iphone --run-slow` 56 passed + 4 skipped, test_remote.py
    `--device=iphone` 17 passed + 3 skipped, on the final build. Left: only the 1-row items below (WRITE_TENSOR
    payload) and, if ever wanted, pinning in the test harness / an app-level "pin when the budget allows" policy
  - [x] per-case memory (Mac, `measure_qwen3asr_memory.py --where mac`; qwen3-asr.md "Memory per case"): CPU
    footprint = written KV + 0.1-0.25 GB of arenas / scratch (e2e 300 s peak 0.84 GB, iPhone 0.86); GPU ≤ 0.18 GB.
    The 2048-row prefill arenas add ≤ 0.2 GB: not shrunk (≤ 4 % of the working set, prefill speed risk); the
    weights' eviction is the problem
  - [x] WRITE_TENSOR / PUT_BLOB stream payloads > 16 MiB straight into the tensor / blob file (2026-11-10; test)
- [x] iPhone CPU: re-measure kGemvTasksPerThread (was 3) + LM-head rows + kSmeMinM (2026-11-07, one deploy per
  setting, alternating, cool phone; qwen3-asr.md "CPU decode GEMV streaming" / "Q5 CPU kernels"): decode step C = 480
  tpt 1 / 2 / 3 = 48.7 / 40.8-42.5 / 49.4-50.1 ms -> 2; LM head 2 vs 4 rows 6.8 vs 7.0 ms -> 2; SME2 from M 5 (wins
  1.6-4x over the NEON tiles at every M 5-128; was 16). New kernels + final setting validated on the phone (fused CPU
  kernels + Qwen CPU model tests, slow tiers)
- [x] iPhone: re-measure the GPU tile / GEMV-group rules (2026-11-10: w12 GEMV shapes + LM head shape within noise on
  the iPhone, tensor tiles re-measured 2026-11-07; the CPU half of this item is done above)
- [x] GPU decode: rmsnorm folded into the next GEMV: new ops `rmsnorm_gemm_opt` / `rmsnorm_gemm_swiglu_opt` (CPU +
  GPU; contract doc updated). M = 1 on the GPU: one dispatch (`lk_f16o_rms_gemv`, each threadgroup normalizes the row
  with lk_f16_rmsnorm's exact sum order); else rmsnorm into a workspace output + the GEMM. Bit-identical to the
  composition (tests/kernels/test_f16_rms_gemm.py, 36 cases). Back-to-back A/B decode C = 480: 12.64 / 12.67 ->
  11.92 / 12.07 ms
- [x] GPU decode: down / qkv / o GEMVs at ~300 GB/s vs swiglu 335 and lm_head 376 (2026-11-10, w12 era: shapes,
  vector x loads, two-step loads, SLC prefetch, 1 row per simdgroup all measured in-model: none better; iPhone at the bus)
- [x] GPU prefill at short T: 64x64 steel tiles only from M >= 1024 (`kOptMin64Rows`, Mac): prefill 10 s 77.5 ->
  62.6 ms (llama.cpp Metal 68), 30 s 162 -> 145 (167), enc 30 s 56.7 -> 55.5, enc 300 s ~611 -> 540; a 2048-row
  chunk keeps 64x64 (736 vs 826 ms with 32x32). Threshold re-checked at M = 789 (prefill 60 s) with alternating runs
  (GPU timings drift ~10 % with heat between separate runs: only alternate A/B counts): 32x32 278-294 ms vs 64x64
  291-335, so 1024 stays
- [x] bench_qwen3asr.py: the KV cache is reused while big enough (it was reallocated + zeroed, 2.9 GB, whenever the
  capacity bucket changed: e2e 30 min's two passes alternate buckets)
- [x] Note: prof-lokinfer's GPU profile shows ~0.9 ms of gaps at segment boundaries that unprofiled calls don't have
  (e2e 12.74 vs kernel sum 12.5 ms): a profiling artifact (2026-11-10: prof-lokinfer overhead measures unprofiled calls
  from commit feedback instead; the iPhone mid-op budget-commit stamp loss fixed)

### Iteration speed for large models (user, 2026-11-06: "being able to iterate / bench / profile quickly over large models is important"; playbook: docs/big-models.md)
- [x] Cost of `RemoteDevice.load(CompiledModel)` when every blob is cached (Qwen3-ASR generate, measured 2026-11-06):
  build 1.5 s + .lkm write 1.1 s + sha256 1.4 s (now 8 threads: 0.2 s) + 226 HAS_BLOB round trips (now one BLOBS
  query, 2026-11-06). Split straight from the in-memory model (2026-11-06: `_lokinfer.lkm_split` = C++ `lkmSplit`:
  the skeleton + zero-copy views of the constants; no .lkm written, no 3.4 GB in-memory copy; byte-identical to the
  file's split, tests/python/test_remote.py::test_lkm_split_matches_saved_file). Left: the graph build itself (1.5 s)
- [x] prof-lokinfer on the iPhone with mutable inputs: allocate them as device tensors and profile through RUN2
  (today: a hand-written set_profile / run2 / take_profile script) (2026-11-06: collect.py's iPhone path holds every
  input >= 1 MB as a device tensor, zeroed ones never sent, and times / profiles through RUN2)
- [x] tests/conftest.py transparent remote path: keep a device-resident copy per mutable host array (re-upload only
  when the host array changed: checksum), and build the result objects without re-running the graph on the Mac
  (2026-11-06: `_mirror` per argument slot / dtype / shape, blake2b of the last synced contents, LRU <= 1 GiB; the
  local run happens once per model, to learn the outputs' devices; read-back of mutable inputs stays)
- [x] (2026-11-06) Debug builds compiled shaders at -O0, where lk_f16o_gemm_swiglu_64x64 fails pipeline creation
  ("exceeds available stack space"): build/lokinfer-serve and `--device=serve` could not run Qwen3-ASR on the GPU.
  cmake/LokiMetal.cmake: always -O3 (cache var LOKI_METAL_OPT for a one-off -O0)
- [x] (2026-11-06) One LokiHost crash failed every later test of the session (108 tests on the dead connection):
  `RemoteDevice.reconnect()` + the harness reconnects before the next test (tests/conftest.py)
- [x] (2026-11-07) `--device=iphone` sessions piled up every test's models until iOS killed LokiHost: FREE_MODEL
  message (18, "free_model"); the harness frees each test's models by id (`LOKINFER_TEST_MEMLOG=1` prints the
  executor's memory after every test)
- [x] (2026-11-06) Test fixtures leaked `lokinfer-serve` processes when a call or shutdown failed (7 piled up; the
  next runs timed out on gpu_inspect): the fixtures now kill the server in `finally`
- [x] `--quick` mode for bench_qwen3asr*.py (1 warm-up + 5 runs, never recorded) for A/B during development; the full
  decision-11 protocol only when recording (2026-11-06: `--quick` on bench_qwen3asr.py and bench_qwen3asr_iphone.py,
  3 runs for calls > 10 s, iPhone e2e one pass; refuses `--record`. Mac GPU decode 2 s + enc 5 s + e2e 5 s in 8.5 s)
- [x] Remote `clear_blobs` + blob storage report (the phone accumulates superseded weights and whole-model blobs)
  (2026-11-06: message BLOBS (17), feature "blobs": `dev.blobs()`, `dev.clear_blobs(keep=...)`,
  `dev.remove_blobs(shas)`; tests/python/test_remote.py; the phone held 1,390 blobs / 4.79 GB). Mode 3 (feature
  "blobs_query", `dev.stored_blobs(shas)`): which blobs are stored in one round trip; the split upload uses it instead
  of one HAS_BLOB per constant
- [x] iPhone benches: thermal gating per device (cool to "nominal"/"fair" before each device's sweep; today the CPU
  sweep ran at "serious" after an hour of tests) (2026-11-06: per case, not per device: `bench_qwen3asr_iphone.py
  --cool-to nominal|fair --cool-max-wait S` (default nominal, 600 s), the wait is printed and the state recorded)

### Qwen3-ASR phase 2 — GPU forward-pass performance (user's guide: `docs/model-inference-optimization-guide.txt`; started 2026-11-09)
Scope (user): GPU only (Mac first, iPhone when granted), forward-pass benchmark loops only (no E2E pipeline work, no
full-block megakernels), outputs unchanged up to f16 rounding. Every section is a hypothesis: bound its gain from the
profile first, implement, A/B, then keep or drop with a written verdict and numbers. Drop rule: an item whose
measured upper bound is < 2 % of its stage is closed with the bound written down. Process: per item research
(online + other frameworks) → short plan note → implement → review → tiered tests → A/B → docs; worklog entries
with real timestamps. Kokoro / GPT-2 guard (Goal 1) checked on the affected cases before any shared runtime /
kernel change lands.

Starting point (Mac GPU, 2026-11-06 profile, docs/models/qwen3-asr.md): enc 30 s 54.7 ms (audio_cnn 41 %, GEMMs 55 %
at 6.6–8.2 TF/s), prefill 30 s 144 ms (GEMMs ≥ 90 % at ~8 TF/s), decode 12.1 ms (GEMVs ~80 % at 270–330 GB/s, LM head
14 %, attention 5 %).

Order (first pass; then review → new items → next pass):
- [x] P0 Dev-speed protocol: test / bench tiers per change size (S: op tests of the touched kernel + `--quick` 1–3
  cases; M: + Qwen default tier; L: + slow tier + Kokoro/GPT-2 guard cases; XL: everything, once before commit);
  iPhone batched into granted windows, never waited on idle; written in docs/benchmarking.md (2026-11-09: "Iteration
  protocol" S / M / L / XL table + rules)
- [x] P1 Profiling: speed-of-light report — per kernel FLOPs + bytes from shapes, roofline % of the device peak
  (measured peak BW / TF/s per device), compute- vs memory-bound tag, "headroom ms" = time − SOL time, sorted; e2e
  vs kernel-sum gap (runtime overhead); per-dispatch GPU timestamps; GPU counters per kernel joined into the same
  report; research Apple's own guidance (WWDC Metal debugging / GPU counters, AGX occupancy, register pressure)
  - [x] (2026-11-09) speed of light per kernel (compulsory bytes, FLOPs incl. attention / audio_cnn, measured peaks
    in perf/device_peaks.json, % SOL, headroom, bound), GPU idle = e2e − busy, quiet-call filter (a noisy call had
    inflated prefill rows 28 %), console + run.json + report.html; tests/tools 55 passed (docs/profiling.md)
  - [x] (2026-11-09) per-dispatch GPU times: profile level 2 writes a counter-heap timestamp after every dispatch;
    `prof-lokinfer run --dispatch-times`; the Metal dispatches table gets total_ms per function (Mac; tests/tools)
  - [x] per-kernel GPU counters ("ncu mode"): `prof-lokinfer counters` (I2.5, 2026-11-09)
  - [x] iPhone peaks measured (in-model, 2026-11-10: 112 GB/s, 9.0 TF/s)
- [x] P2 Runtime options: one `RuntimeOptions` struct for every runtime knob now in env vars (replay, in-flight,
  early commit, work budget, GEMM flavour / tile, ...), Python + C++ API + per-model/device JSON config, used by the
  benches (2026-11-09: `settings` map, env > setting > default, validated keys; compile / load / set_options /
  RemoteDevice.load (feature `runtime_options`); models/qwen3_asr/runtime_options.json read by both Qwen benches and
  prof targets; tests: C++ [options], tests/python/test_runtime_options.py (incl. remote), docs/runtime.md. CPU knobs
  stay env-only. The phone's LokiHost needs a redeploy for remote options)
- [x] P3 Runtime overhead audit (encode time, single thread): measure CPU encode µs per dispatch / per call for each
  Qwen stage; cache per-kernel work (arg tables, pipelines, params) across calls; then encode strategies (commit
  every N, multi-thread encoding into several command buffers) — only if P3's measurement shows encode on the
  critical path
  - [x] (2026-11-09) `prof-lokinfer overhead` (command-buffer GPU times from commit feedback: full-speed calls;
    start / busy / gaps / tail, residency commits, alternating --ab variants). Decode C=480 idle 0.7–1.1 ms per call
    (5–8 %): encode itself 0.43 ms, overlapped; gaps after the 2-kernel early commit -> `gpu.commit_growth` 4,
    default on macOS (GPT-2 decode −3 to −7 %, Qwen decode −2.8 %, GPT-2 prefill −3 %, Kokoro −2 %); small inputs
    copied instead of wrapped (1 -> 0 residency commits per decode call)
  - [x] (2026-11-10: start 0.12 + tail 0.08 ms of a 9.8 ms decode call = 2 %; hiding it needs the next step enqueued
    before reading the token = phase 3's device-side argmax pipelining) start latency: commit -> GPU start ~0.2 ms on Qwen decode vs ~0.08 on MNIST (not the residency set, not
    DVFS); only pipelined decode (phase 3) hides it fully
  - [x] iPhone: commit growth A/B: no effect (33.58 vs 33.56 ms), stays off on iOS (I2.8)
  - [x] (verdict) multi-threaded encoding: not needed for Qwen (encode 0.43 ms of a 12 ms GPU-bound call, overlapped);
    revisit only for a CPU-bound model
- [x] P4 Replay (ICB) deep-dive on decode (≈200 dispatches): re-measure, research others' ICB results (MLX, llama.cpp,
  Apple forums), per-command GPU cost, barriers vs ICB ranges; verdict with numbers (2026-11-09, `prof-lokinfer overhead`, alternating: Qwen decode C=480 replay 15.66 ms vs the
  same single command buffer without it 15.42 vs the default (commit growth) 14.64; replay's GPU busy +7 % (14.99 vs
  13.98 ms) for −0.8 ms of idle; GPT-2 decode 2.31 / 2.33 / 2.23; MNIST B=1 0.211 / 0.191 / 0.188. Same root cause as
  2026-11-02 (each indirect command costs ~1 µs more GPU time); research found no published counter-evidence. Stays
  opt-in; commit growth is the better answer to the same CPU-encode problem)
- [x] P5 Concurrent dispatch audit: barriers per Qwen call, which are false (byte ranges overlap but data doesn't),
  op reordering to overlap independent small kernels (e.g. q/k norm, KV write, decode attention combine)
  - [x] (2026-11-09) barriers per call (gpu_counts, overhead tool): decode 195 / 200 dispatches, prefill 223 / 228,
    enc 179 / 184, GPT-2 decode 82 / 86: every dispatch but each command buffer's first waits on the previous one —
    the chain is strictly serial, nothing to overlap as the graph stands (~1 µs drain per dependent dispatch, ~0.2 ms
    per decode step: fewer kernels is the lever, P11)
  - [x] (2026-11-10: built + measured, no gain: +0.6 to +3.2 % in-model although SLC-warm GEMVs are 20-60 % faster in
    isolation; removed) DRAM-idle overlap: prefetch the next GEMV's weights into the 48 MB SLC concurrently with the low-bandwidth
    attention / qknorm kernels (~21 µs per layer at ~94 GB/s); bound ~0.4 ms per decode step. Needs a quiet GPU
- [x] P6 Graph breaks / init hoisting / copies audit of the 3 Qwen graphs (syncs, dim.read, ops that belong in init,
  copies of inputs / outputs / KV) (2026-11-09, decode final IR: init = the external weights only, no kernel left in
  exec that belongs in init; exec = one gpu_only mem.plan, a no-op cpu_to_gpu sync of the audio rows, the logits
  output + one gpu_to_cpu sync at the end; no dim.read, no CPU kernel: one GPU segment, no graph break, no copies
  (inputs wrapped, KV mutable in place). Small waste: each rmsnorm+GEMM's unused [T, K] workspace is planned in the
  arena (4 KB per op at T = 1) — P12 scratch buffers)
- [x] P7 Decode GEMV bandwidth (the biggest lever): bytes moved vs ideal per GEMV, weight packing (interleaved /
  tiled layouts for coalesced 16-B loads, done at init), whole-MLP fusion for decode (rmsnorm + gate/up + SwiGLU +
  down), LM head; target ≥ 90 % of measured peak BW
  - [x] (2026-11-09) [N, K] weights (HF layout) + new GEMV kernels + transposed SwiGLU GEMMs: built, 165 kernel tests,
    logits match; microbench +5–15 % GB/s per shape, but in-model decode only −2.6 % (separate rmsnorm) and prefill
    +2 %: not the default (`lm_weights="nk"` opt-in). Lesson: the rmsnorm-prologue GEMVs need few, big threadgroups;
    a microbench without the prologue missed it
  - [x] GEMV shape per op (in-model A/B on Mac + iPhone 2026-11-09 / 10: defaults best), LM head (w12, 99 % SOL);
    whole-MLP decode fusion bounded by the dispatch-removal results (0 % twice): not built
- [x] P8 Prefill / encoder GEMM efficiency: steel 7–8 TF/s vs MPS 8.75 vs peak; tiles per shape, autotuning infra
  (per shape / device, results stored in the config), weight packing for GEMM, MLP fusion for prefill (dual-GEMM is
  already there: gate|up + SwiGLU), shader compile options / function constants
  - [x] (2026-11-09) tuning infra: steel tile variants (f16.steel_small / f16.steel_big, 8 tiles x 4 kernels, 64 tests)
    + `prof-lokinfer tune` (grid of settings, alternating in one process, ranked, prints the runtime_options entry)
  - [x] (2026-11-09) tile sweep (8 tiles, prefill 30 s) then head-to-head (8 rounds) on prefill 10 / 30 s and enc
    10 / 30 s: the default 32x32x32 wins everywhere (32x64x32 +0.6 to +5.1 %; MLX's 64x64x16 +6 %). No change; the
    steel GEMMs are at 7–8 TF/s of ~10 achievable: the remaining gap is in the MMA loop itself (MPS 8.2–8.75)
  - [x] (2026-11-09) MPS f16 vs our steel on the prefill 30 s shapes (M = 401): ours is faster on every shape (incl.
    the fused rmsnorm / epilogues): gate|up 7.51 vs MPS 6.83 / 7.14 (nn / nt) TF/s, down 7.33 vs 6.46 / 6.69, qkv 7.43
    vs 6.69 / 6.81, o 7.12 vs 6.44 / 6.66; encoder qkv 383 x 1024 x 4096 MPS 6.92 / 7.14. MPS is not a path; prefill
    GEMMs are near the practical limit for M ≈ 400 (the 10 TF/s "achievable" peak overstates their headroom)
  - [x] audio_cnn's conv GEMMs: implicit GEMM bounded at ~0.5 % of the encoder after the im2col change (I2.3);
    batch / tile tunes measured (f16.cnn_batch, steel tiles): defaults best
- [x] P9 audio_cnn (41 % of the encoder): SOL analysis, im2col avoidance (implicit GEMM), conv fusion
  - [x] (2026-11-09) per-dispatch GPU times (`prof-lokinfer run --dispatch-times`, profile level 2) split it: conv2 +
    conv3 GEMMs 15.4 ms (8 TF/s), conv1 3.8 ms for 0.8 GFLOP (one output channel per thread, 9 broadcast reads,
    2-byte writes), im2col 2.0 ms. New lk_f16o_conv1x8 (8 channels per thread, vector writes): conv1 1.25 ms; enc 30 s
    55.4 -> 52.8 ms (−4.7 %); audio_cnn tests 15 passed
  - [x] (2026-11-10) implicit-GEMM conv bounded (im2col 1.18 ms now, net ~0.3 ms); conv1 1.77 ms of enc 30 s: without
    GELU 1.08-1.21 ms (precise erf GELU ~0.6 ms; a cheaper GELU would change numerics kept precise on purpose), the
    rest ~4x the 0.25 ms write bound; total upside <= ~1 ms (2 % of the encoder): not pursued
- [x] P10 (2026-11-10 verdict) the [layer][K/V][pos][kv_heads x HD] layout already streams 256 B per key per kv head
  (decode attention at 289 GB/s = 77 % at C = 15600; more keys in flight / more splits measured worse); paged / blocked
  layouts serve multi-sequence batching (not this single-stream use); the remaining lever is fewer KV bytes (8-bit KV:
  lossy, needs a precision decision) and the qknorm fusion is bounded at <= 1.5 % (I2.4). KV cache layout + attention fusion (qknorm + RoPE + KV write + attention): research paged / blocked
  layouts (vLLM, FlashInfer, MLX, llama.cpp), decide by measurement (attention is 2–5 % today: long contexts first)
  - [x] (2026-11-09) decode key-split size (f16.attn_keys_per_split 32 / 64 / 128 / 256 at C = 480 / 4096 / 15600):
    differences within ±3 % noise and not consistent between runs; default 256 kept. MLX's sdpa_vector design (2-pass
    split, duplication-free GQA) = ours
- [x] P11 (2026-11-10: audit docs/impl-notes/phase2-fusion-and-io-audit.md; its candidates tested in-model: I2.4 bound, I2.11, im2col / layernorm kept, P5 removed) Fuse more kernels: list adjacent-kernel pairs from the IR (output / input / horizontal fusion), compare with
  llama.cpp Metal / MLX kernel lists for the same model
- [x] P12 Compiler features: scratch buffers visible to the planner (audio_cnn, decode attention partials), multi
  entry-point graphs (one init, shared weights, shared arena planning), buffer padding / alignment requirements per
  op — each with unit + E2E tests, kept if they help (memory or speed)
  - [x] (2026-11-09) scratch buffers: `kernel_op(scratch=k)`, structural `{scratch = k}`, verifier rule, lit tests;
    first users rmsnorm_gemm[_swiglu]_nk_opt (docs/compiler.md "Scratch buffers")
  - [x] (2026-11-10: decode attention partials -> scratch result done, timings unchanged, 7.6 MB of private buffers
    gone; audio_cnn stays private by decision: the arena is grow-only like the private buffer (no memory saved) and a
    compile-time size must assume the larger per-device batch (8, macOS) -> +44 MB on the iPhone (batch 4)) convert audio_cnn_opt / decode attention partials (no speed / memory gain for Qwen: cleanliness, removes the
    hidden commit + wait on growth)
  - [x] multi entry-point graphs (one init, shared weights, shared arena planning): built 2026-11-09 (I2.6)
  - [x] buffer padding / alignment requirements per op (measured, I2.7: not needed for current models)
- [x] P13 Memory planning audit: hand-computed minimum vs planned / measured per stage, fragmentation, fixes
  (2026-11-09, Mac GPU profiles: decode plan 0.02 MiB; prefill 30 s 9.4 MiB planned vs a 7.83 MiB lower bound (peak of
  live activations: h, qkv, att, mlp [T, 6144], workspaces at T = 401) = 83 % efficient, arena 15 MiB after the pool's
  size-class rounding; encoder 30 s 5.25 MiB planned at 100 %, arena 14 MiB. Activations are < 1 % of the 2.8 GB of
  LM weights; the biggest non-weight allocation is audio_cnn's private 86 MB scratch (8 chunks x 10.7 MB). Nothing worth
  fixing in the planner for Qwen; candidates: audio_cnn scratch to the planner (P12) or a smaller CNN batch)
- [x] P14 (2026-11-10: audit docs/impl-notes/phase2-fusion-and-io-audit.md; findings #1-#5 each A/B'd: im2col v8 + layernorm v4 kept, w12 x vector loads neutral, decode attention UN = 8 and prefill pairs worse, rmsnorm reverted) Kernel I/O static specs: scalar vs vector loads, index math (div / mod) in the fused kernels (AIR dump)
- [x] P15 (2026-11-11: closed with I2.2) Lossless weight compression for decode (bandwidth-bound): entropy of f16 weights, decode cost in the GEMV;
  expected negative for f16 (5-bit exponent), bounded experiment
  - [x] (2026-11-09) analysis: Qwen's f16 LM weights are bf16-origin: exponent <= 15 (4 bits) everywhere, low 3
    mantissa bits zero except 0.12 % (subnormals) -> 12-bit planes (hi byte + lo nibble; 3-op unpack) exact for 99.88 %,
    lossless with an exact correction list (~3 per row). Microbench bit-exact; under GPU contention already -12 to -20 %
    on qkv / gate|up / down (o slower: look at it). My "expected negative" was wrong for bf16-origin checkpoints
  - [x] (2026-11-09) production path: w12 GEMVs (decode −15.5 %), 12-bit steel GEMM, unpack kernel, "w12u" one-layer-
    ahead unpack; prefill +5–20 % without an f16 copy -> opt-in, not the default (user: no weight duplication).
    docs/kernels/gemm.md "12-bit weights"
  - [~] (2026-11-10: iPhone tensor-op direct GEMM up to 112 rows; the standalone unpack is bandwidth-bound (iPhone 4.9 GB
    in 41 ms ~ the bus), so a cheaper unpack ALU would not speed it) a dequantizing GEMM that costs ~nothing at M = 100–2048 (cheaper unpack: 2 weights per 32-bit op; unpack
    amortized over 64+ rows of A; look at MLX's qmm loaders) -> then w12 as the default (decode −15 %, memory −0.8 GB)
    - Search online first: dequantizing GEMMs at M = 100-2048 on Apple GPUs: MLX qmm / quantized.metal (loaders that dequantize per tile), llama.cpp mul_mm.metal dequant-in-loader for Q8/Q4, Marlin / Machete / FLUTE / LUT-GEMM papers and source (Nvidia mixed-input GEMMs), CUTLASS mixed-input GEMM docs, posts on Metal simdgroup / tensor-op GEMMs, issues on MLX quantized prefill speed
  - [x] iPhone (105 GB/s: likely a larger decode win; prefill would need the tensor-op path): decode −20 %, e2e −17 to −20 %, default (I2.8)
- [x] P16 Double buffering: verdict note (in-flight segments already cover independent iterations; decode needs
  device-side argmax = phase 3 E2E) (2026-11-09: measured what it would hide: a synchronous decode call's GPU start
  latency 0.15–0.35 ms + tail 0.1 ms (prof-lokinfer overhead). For N independent forward passes the two in-flight
  command buffers already overlap encode and GPU work; for autoregressive decode step N+1 needs token N, so hiding the
  start / tail needs the argmax on the device and the next step enqueued before the read-back: phase 3 (E2E), not a
  forward-pass optimization. Benchmarks keep timing synchronous calls, like the baselines)
- [x] P17 iPhone pass when granted: port / re-tune the Mac winners (GEMV tiles, configs), record rows
  - [x] w12 on the iPhone (default since 2026-11-09 evening; e2e −17 to −20 %, see I2.8). Tensor-op GEMM fed from
    12-bit tiles built 2026-11-10 (I2.17): used up to 112 rows; the unpack (41 ms of prefill 30 s) remains above
  - [x] commit growth A/B on iOS: no effect, stays off (2026-11-09). `overhead` through the remote executor built
    (2026-11-10, CB_TIMES): iPhone decode idle 0.53 ms of 25.3 (2 %)
  - [x] [N, K] weights: tensor-op transposed SwiGLU tested on the phone (2026-11-10, 33 passed); iPhone peaks measured
- [x] P18 Review pass: everything above, new items, next iteration (first review 2026-11-09 ~14:45, Mac GPU, after
  iteration 1: decode C=480 ~11.5 ms (commit growth), prefill 30 s ~168 ms, enc 30 s 52.8 (conv1x8), prefill 300 s
  (one 2048-row chunk) 740 ms. Speed-of-light map now: prefill / encoder GEMMs 7.1–7.9 TF/s and faster than MPS (near
  the practical limit); decode GEMVs 74–86 % of 375 GB/s; LM head 98 %; attention prefill 4.9 TF/s = 13 % of a 2048-row
  chunk. Iteration 2 below, ranked by measured bound)

#### Iteration 2 (review 2026-11-09)
- [x] I2.1 Prefill attention (flash, causal; closed 2026-11-11 by I3.6: lko_flash2 past 2048 keys on the Mac): 4.9 TF/s vs GEMMs 7.9; 13 % of prefill 300 s (bound ~50 ms of 740),
  3 % of prefill 30 s. Read MLX's steel attention / FlashAttention-2 tricks (causal block skipping, larger K tiles,
  exp2, fewer rescales), A/B on T = 2048 pos 0 and T = 401
  - [x] (2026-11-09, kernel bench, per layer, baseline T = 2048 pos 0 / T = 401 pos 3517 / T = 2048 pos 13570 =
    3.74 / 2.67 / 46.6 ms): Q as half fragments (scale on S) 3.76–3.80 / 2.68–2.71 / 46.8 (no gain: the MMA operand
    type isn't the limit); 16 query rows per simdgroup (RB = 2) 5.8 / 5.8 / 74.5 (register spills); MLX-style phased
    K / V in one buffer with 64-key tiles 4.8 / 3.6 / 70 (more S fragments + 2 extra barriers per tile). Kept: the
    32-key, 8-row kernel (lko_flash is now templated on RB for later tries; the phased variant was reverted). At long contexts this is
    big: one 2048-row chunk at pos 13570 spends ~1.3 s of attention vs ~0.65 s of GEMMs
  - [x] (2026-11-09) counters (`prof-lokinfer counters "attention_gqa prefill T=2048 pos=0"`): ALU limiter 74 %, F32
    utilization 56 % (GEMM: 85 %), compute occupancy 12 % (GEMM: 36 %): register-bound occupancy (16 float Q + 16 float
    O fragments per simdgroup at HD = 128) leaves latency unhidden
  - [x] (2026-11-09) MLX's head-dim split (`lk_f16o_attn_gqa_split_hd128`, setting f16.attn_hd_split = 1; 8 simdgroups
    = 4 blocks x 2 halves, partial S exchanged through threadgroup memory): correct (attention tests pass with it on)
    but slower on the M2 Max: pos 13570 50.1 vs 45.6 ms, T = 401 2.72 vs 2.64 (the S exchange + extra barrier cost
    more than the occupancy gains). Kept opt-in (default off) for an iPhone A/B (different register budget)
  - [x] (2026-11-10) K transposed on load: neutral (reverted). q-head pairs sharing K / V tiles: +1.3 % (off). Mac
    ideas exhausted for now; at long contexts attention still dominates prefill (pos 13570: ~1.3 s vs ~0.65 s of GEMMs
    per chunk): next would be a Mac flash kernel with 16-row fragments / larger K tiles modeled on the iPhone's
    tensor-op kernel structure (simdgroup_matrix instead of matmul2d) — tried 2026-11-10 in its simplest form (K / V
    fragments straight from device memory, no staging): prefill 300 s ~2x slower; staging is essential on the M2
- [x] I2.2 (closed 2026-11-11 by the f16.w12_path sweeps: per row count the best of direct / tensor / shared / unpack is known; shared never wins) Dequantizing GEMM for w12 (unlocks decode −15 %, LM weights −0.8 GB)
  - [x] (2026-11-09) diagnosis (gate|up GEMM, M = 401, ms; f16 [N, K] 2.62): direct w12 4.07; without the in-loader
    corrections 3.34 (BK 64: 3.17); without the unpack ALU too ~3.0. Standalone B-tile loader microbench (scratchpad
    w12i/loader.mm): loading 12-bit tiles is FASTER than f16 in isolation (split planes 1.18–1.24 ms, interleaved
    1.18–1.21, f16 1.68–1.73: fewer bytes), so the layout is not the problem; inside the GEMM the corrections cost
    ~0.7 ms, the unpack ~0.3, the rest ~0.4 (register pressure suspected). Even corrections-free it stays behind
    unpack + f16 GEMM (2.82)
  - (2026-11-09) the custom loop alone costs +5.7 % vs steel (I2.3), so most of the w12 GEMM's gap is the 12-bit loader
    inside the GEMM (corrections + unpack + registers), not the loop
  - [x] (2026-11-10) in-model: the unpack is 10.3 ms of prefill 10 s (all of w12's prefill cost); the direct GEMM wins
    only at T ~ 50 in one regime and loses in another (+2.7 %), loses at T >= 90: threshold stays 32. (2026-11-11)
    corrections after the K loop: direct −10..−15 % everywhere, wins up to ~50 rows (Mac tuned rule rows<=50, prefill
    2 s −10.5 % GPU busy); still behind unpack + f16 at 64+ rows (+3..+25 %). Closed (2026-11-11): 2-weights-per-op
    unpack (no gain, reverted), 64x32 direct tiles (`f16.w12_tile_small`, +14..+34 % at 64-401 rows): every direct
    variant measured; above ~64 rows unpack + f16 is the structural best on the Mac
- [x] I2.3 Implicit-GEMM convs in audio_cnn (im2col 1.9 ms of enc 30 s, −3.6 %) (2026-11-09, bounded, not built: a
  custom K loop around steel's loaders + MMA (the structure an implicit conv needs) measured 2.44 vs steel's own 2.30
  ms on [401 x 2048] @ [12288 x 2048]^T (+5.7 %: per-iteration aligned/safe branches, no swizzle); on the 15.4 ms of
  conv GEMMs that costs ~1 ms against the 1.9 ms of im2col saved: net ~1 % of the encoder. Revisit with a loop that
  matches steel's templated gemm_loop)
- [x] I2.9 w12 decode GEMVs (2026-11-09): step = 2.73 GB in 10.4 ms = 263 GB/s (gate|up 292, o / down 280, qkv +
  rms 236, LM head 358). Tile shapes in-model: 4x2 stays (8x2 +2 %, 4x4 +9 %). Two steps per iteration with loads
  first: microbench −21 % / −37 % on qkv / o, but in-model +6 % (all) / +1 % (non-SwiGLU only): reverted. Remaining
  idea: qkv's separate rms dispatch (fused rms off: it made decode slower when measured, P-section)
- [x] I2.10 Tied embedding / LM head in w12 (2026-11-09 ~21:10; the head was 23 % of a decode step's bytes): fold
  embed.w12.*, ops embedding_w12_opt / lm_head_last_w12_opt (tests: bit-exact gather, f32-dot bound, Mac 106 + iPhone
  36 w12 tests, Qwen GPU model tests 56 passed). iPhone decode −6.3 %, e2e −4.2 / −4.3 % (5 / 30 s); Mac head 1.70 ->
  1.26 ms, e2e 5 s −3 %. Default with w12; A/B `--lm-weights w12-f16head`
- [x] I2.11 Decode dispatch overhead (2026-11-09 ~21:30): per-dispatch GPU times work again (profile level 2 asked
  for > 4096 timestamps, Metal's counter-heap maximum: the whole profile came back without GPU times; clamped).
  Decode C = 480 (serialized level 2): 57 rmsnorm dispatches 0.57 ms, attention decode 0.46 + combine 0.58 ms. Fused
  rmsnorm in the w12 GEMVs, two barrier-free designs (per-simdgroup pre-pass: +3.7 %; dot(g x, w) scaled by r after
  the loop: +2.8 %): the redundant x / g reads per simdgroup cost more than the separate dispatch. Separate rmsnorm
  stays default; the opt-in fused kernel is now the scale-after version. Open: the combine dispatch (always
  dispatched, even for one split)
- [x] iPhone intermittent GPU watchdog timeout deep into long device test sessions (fixed 2026-11-10 14:45): the Qwen
  test fixture never freed its RUN2-loaded generate graph -> w12 + kn graphs resident together (~7.5 GB, critical
  pressure); freed at teardown, peak 4.4 GB, 56 passed
- [x] iPhone GPU e2e 111 / 300 s rows re-recorded (2026-11-10: 13.67 / 38.57 s)
- [x] (closed 2026-11-11: not seen again) Watch: tests/tools/test_prof_runtime.py's lokinfer-serve fixture errored once in a full run (3 setup errors,
  2026-11-10 18:26), not reproduced in 4 reruns nor in 3 full tiers since (2026-11-11); if it repeats, capture the
  RemoteError text (free_port race?)
- [x] iPhone prefill attention on tensor ops (2026-11-10, lk_f16t_attn_gqa_nax, default on Apple10+): prefill 300 s
  −8.1 %, 30 s −1.8 % (first version). [x] (2026-11-11) tuned: f16.attn_tensor_sg 2 / 4 / 8 x
  attn_tensor_kb 32 / 64 on prefill 300 s and 30 s: the defaults (4, 32) best (64-key blocks +8.5 % at 300 s)
- [x] prof-lokinfer on iPhone prefill: gemm_add_w12 showed 34 TF/s: the work-budget commit dropped the op's end stamp
  (fixed 2026-11-10 in GpuContext::addWork; test)
- [x] P1 iPhone peaks measured in-model (perf/device_peaks.json: 112 GB/s, 9.0 TF/s)
#### Iteration 3 (review 2026-11-10 ~18:30)
SOL now: Mac enc 30 s 73 %, prefill 30 s 75 %, decode C = 480 77 %; iPhone enc 82 %, prefill 73 %, decode 96 % (the
bus). Remaining headroom: Mac decode qkv path (65 % SOL, 0.5 ms) + decode attention (latency, 0.43 ms), Mac / iPhone
audio_cnn (~5 ms each), iPhone prefill unpack above 112 rows (41 ms of prefill 30 s), Mac long-context attention.
- [x] I3.4 Autotuning infrastructure (2026-11-11, user request; docs/autotuning.md): tune rules (per-shape settings),
  lokinfer.tune (strategies + pruning + budget + rule synthesis + results log), prof-lokinfer autotune. First use:
  f16.w12_path sweeps on Mac + iPhone (iPhone rule written to the tuned settings; shared-tile kernel never wins)
- [x] I3.5 Re-tune existing hand-picked settings with the tuner where shapes vary (2026-11-11: decode split size Mac
  no change / iPhone `keys<=4096:0; *:512` (−0.9 % at 6000); iPhone tensor tile per prefill length: no change; w12 path
  rules); CNN batch per clip length (explicit sweeps): Mac 8 / iPhone 4 stay; Mac steel tiles: skipped by expected
  value (8-tile sweep + head-to-heads 2026-11-09 found the default best on every Qwen shape); GEMV shapes per op: done
  (I3.3); 7 decode settings (Mac, thorough local search + explicit confirm at C = 480 / 4000): defaults win (the
  search's walk chased noise -> tuner fixed: move only on a clear win, one final alternating confirm run); LM-layer
  GEMM path / steel tile at 44..401 rows incl. 5 new small-M tiles: default wins
- [x] I3.6 MLX-derived prefill attention variants (2026-11-11, `lko_flash2`, f16.attn_flash2, a rule on keys): 16-key
  tiles −4 to −11 % on attention alone at long context; whole model at <= 2048 keys within +-1 %; prefill 1200 s
  (alternating processes, 4 pairs) −0.3 / −4.7 / −4.8 / −3.8 % -> Mac tuned setting `keys<=2048:off; *:bk16_q0_f0`
  (long-tier model tests pass with it). I2.1's long-context part addressed this way
#### Iteration 4 (guide audit 2026-11-11: docs/impl-notes/phase2-guide-audit.md)

Standing rules (not todo items; in CLAUDE.md): re-read the whole guide before every step; close an item only when the
guide's method for it was followed. Process items:
- [x] I4.0c (iteration 4 audit 2026-11-13: every guide section now has a filled section in docs/model-inference-optimization-guide-details.txt with what was measured; gaps found and done today: lossless KV (I4.25), encode-time table (I4.26), profiler FLOPs bug (I4.27), device standing (I4.28), MFA / MLX reference (I4.7, I4.29), SME2 bound (I4.9); open = user decisions only: I4.30 f16 accumulators, I4.0e / I3.9 discussions, I3.10 snapshot (git), I3.8 night re-record) End of every iteration: audit against the whole guide (like phase2-guide-audit.md), not against this list;
  turn every gap into a new item
  - Search online first: n/a (process rule)
- [x] I4.0d (2026-11-13: every verdict-closed item now has a measurement: P4 / I4.16 replay, P5 + SLC prefetch, P8 / I4.3 / I4.3b shader options, P10 + head-major A/B (I4.25), P11 / I2.4 / I4.4 bounds, MLP bounds; nothing reopened) Re-check every phase-2 item closed on a verdict only (P4 replay, P5 concurrent dispatch, P8 shader
  options, P10 KV layouts, P11 fusion, I2.4 qknorm fusion, MLP fusion...): reopen those whose guide method was not
  followed
  - Search online first: for each reopened item, the sources named by its guide section
- [x] I4.0e (closed 2026-11-13, user: "decide yourself"; every ranked recommendation of the 3 reports was tried or
  settled: dequant report #2 register prefetch = I4.24 lost in-model, #3 MLX staged port on the iPhone 1.7-3.1x slower,
  #4 w12u on the iPhone +2-10 %, #6 stop rule followed (no persistent f16 copy: +0.8 GB for <= 8 %), #1 single-plane
  layout + #5 shift-light unpack = the deferred "merge the 12-bit planes" item; small-M report #0 measured (I4.11 /
  I4.13) -> split SwiGLU built; iPhone CPU report #2 = I4.8 (sgemm rule, BNNS 3x slower), #1 pre-pack killed by the
  I4.9 no-zip bound, #3 E-cluster SME and #4 KleidiAI not pursued (CPU = lowest priority; MpGEMM measured KleidiAI
  below Accelerate on M4)) Discuss the 3 research reports on the llama.cpp lead (dequantizing GEMMs, small-M GEMMs on Apple GPUs,
  iPhone CPU f16 GEMMs) before applying anything
  - Search online first: done by the 3 agents (docs/impl-notes/research-dequant-gemm-prefill.md,
    research-small-m-gemm-apple.md, research-iphone-cpu-f16-gemm.md)

- [x] I4.8 iPhone CPU prefill GEMMs (research: docs/impl-notes/research-iphone-cpu-f16-gemm.md; per-step search:
  Accelerate sgemm on SME ~1.8 TF/s per core, scalable.uni-jena.de; MpGEMM arXiv 2512.21473): new setting
  f16.cpu_gemm (sme / amx / sgemm, or a rule on rows; Accelerate path now compiled on iOS). iPhone CPU, whole model:
  sme wins prefill 2 / 5 s (sgemm +58 / +18 %), sgemm wins 10 / 30 s (−10.5 / −23.6 %: 488 / 1139 ms vs llama.cpp
  482 / 1218); BNNS on iOS 3x slower. iphone-cpu tuned setting `rows<=120:sme; *:sgemm`. Mac CPU model tests (forced
  sgemm) 28 passed. Left: re-record the iPhone CPU prefill rows; why our SME2 kernel loses at >= 149 rows (the
  report's in-loop zips) is item I4.9
- [x] I4.10 Split-K for small steel grids (research: MLX matmul.cpp split-K rule + steel_gemm_splitk, MLX #3017 / #3584,
  AMD low-latency GEMM post): lk_f16o_gemm_sk_nt + lk_f16o_sk_reduce, setting f16.steel_splitk (target threadgroups;
  w12 tests 60 passed incl. a split shape). Mac prefill 5 / 10 / 30 s GPU busy: target 512 −2.1 / −1.1 / −1.2 % in
  the sweep, then 0.0 / +1.1 % in a 12-round confirm -> no gain, stays off (opt-in)
- [x] I4.11 llama.cpp's real per-op times on our model (test-backend-ops perf on test-export-graph-ops of the Qwen3-ASR
  GGUF at T = 50 / 149): per layer 1105 / 2230 us (4.0 / 6.7 TF/s) vs ours 1640 / 2960 (layer workload); but
  test-backend-ops repeats one op (its weights stay in the 48 MB SLC), so per-op numbers are optimistic. Port of
  kernel_mul_mm's structure (lk_f16o_mm_nt, f16.mm_nt = llama; 64x32 tile, blocked transposed weights in TG
  memory, half x half MMA, clamped rows; w12 tests 30 passed): +3.8 / +0.7 % vs our steel at 50 / 149 rows (after
  unrolling its register-array loops; +9.6 % before) -> the kernel structure is not the gap; opt-in. Next
  hypothesis: llama.cpp's concurrent dispatch (separate Q / K / V and gate / up GEMMs overlapping) -> I4.12
- [x] I4.13 Where llama.cpp's prefill 2 s lead really is (2026-11-11): its own toggles (GGML_METAL_CONCURRENCY_DISABLE /
  FUSION_DISABLE, ggml-metal-context.m) on its prefill 2 s: 33.7 -> 37.8-38.1 ms without concurrency (+12 %), 35.1-35.6
  without fusion (+5 %): its concurrency overlaps its separate Q / K / V and gate / up GEMMs (ours are fused already).
  Our per-kernel profile at T = 50 vs its per-op times x 28: qkv + o + down 19.3 vs 19.3 ms (equal); gate|up SwiGLU
  18.3 vs 11.9 ms (its plain GEMMs + SWIGLU op) -> f16.swiglu_split (one plain direct GEMM over the 2N rows with float
  output + lk_f16o_swiglu_rows, same single rounding; w12 tests 566 passed, Qwen GPU model tests 56 passed): LM
  layer 33 / 50 rows −6.4 / −5.6 %, prefill 2 s GPU busy 41.5 -> 39.7 ms (−4.2 %). On the unpack path too (the
  split-K kernel with one split = a float-output steel GEMM, into the shared buffer; tests 150 passed): 83 / 149 rows
  +1.0 / −0.7 % (enough threadgroups there) -> mac-gpu `rows<=50:split; *:fused`. iPhone direct path (<= 16 rows): −2.1 / −1.9 % at 8 / 16 rows, on-device
  bit-identical -> iphone-gpu `rows<=16:split; *:fused`
- [x] I4.12 (answered by I4.13: llama.cpp's concurrency overlaps its unfused GEMMs; ours are fused) Concurrent dispatch for small-M prefill: how llama.cpp's Metal backend overlaps independent ops, and
  whether splitting / overlapping our GEMMs at M <= 150 fills the GPU better
  - Search online first: ggml-metal concurrency (n_cb, MTLDispatchTypeConcurrent, ggml_metal_graph_optimize /
    mem-range checks), llama.cpp PRs on Metal concurrency, Apple docs on concurrent compute encoders
- [x] I4.14 MLX's staged quantized-matmul structure for iPhone 12-bit prefill (research: MLX quantized_nax.h
  qmm_t_nax_staged_impl; docs/impl-notes/research-dequant-gemm-prefill.md #3): lk_f16t_gemm_w12st_nax (128 threads, 4 x
  16 rows, BN 64, BK 64, next-step weights + A prefetched into registers before the MMAs, double-buffered padded tile,
  half4 tile reads, one barrier per step; f16.w12_path choice "staged"); on-device outputs within one f16 rounding.
  iPhone LM layer sweep 64..2048 rows: staged +64 to +215 % vs the best (unpack above 112 rows, tensor up to 112) ->
  not used (16-row-per-simdgroup fragments are the slow part on this GPU, as the 2026-11-10 tile notes found); the
  sweep re-derived today's iPhone rule `rows<=112:tensor; *:unpack`
- [x] I4.15 w12u on the iPhone (research report #4: the next layer's unpack overlapping this layer's GEMM, plausible
  on the tensor units): bench_qwen3asr_iphone --quick, 2 alternating passes: prefill 10 s 101.4 -> 110.8-111.8 ms
  (+9-10 %), 30 s 183.5 -> 186.7-187.1 (+2 %) -> no. The iPhone 12-bit prefill above 112 rows stays unpack + f16
  (staged kernel and overlap both lose; the unpack is at the bus limit)
- [x] I4.1 (2026-11-11) research pass for every phase-2 section: docs/impl-notes/research-attention-kv-fusion.md,
  research-runtime-replay-concurrency.md, research-packing-compression-profiling.md (+ research-dequant-gemm-prefill.md,
  research-small-m-gemm-apple.md, research-iphone-cpu-f16-gemm.md). Closed with evidence: whole-MLP fusion (nobody
  ships it; launch gaps measured 0 %), prefill RoPE/QKV fusion (vLLM/SGLang keep it off), paged KV for speed (<= 1 %),
  concurrency reordering for decode (our graph is a dependency chain; llama.cpp's gain overlaps unfused ops), runtime
  entropy coding of weights (decoders reach 27-76 % of bandwidth at batch 1). New items below (I4.16-I4.23)
- [x] I4.16 Replay redone with cubecl's fix (copy a never-run ICB into a private ICB before every replay: Apple's driver
  slows an ICB replayed unchanged, 10 -> 23 ms over 20 replays on an M2 Pro); microbench first (50 replays: current /
  copy-in / private / direct), then the P4 A/B on Mac + iPhone
  - Done 2026-11-11: `gpu.replay=2` (GpuReplay keeps the shared master ICB, every submit blit-copies it into a
    private ICB and executes the copy; `GpuContext::executeIndirect(icb, n, exec)`). Outputs bit-identical. Qwen decode
    C=480, 160 calls per mode, two alternating passes, median ms per call window (2-10 / 10-20 / 20-40 / 40-80 /
    80-160): replay=0 9.55 9.42 9.34 9.36 9.40 and 9.36 9.35 9.38 9.40 9.29; replay=1 9.73 9.73 10.12 10.66 10.27 and
    9.58 9.58 9.69 9.59 9.73; replay=2 10.03 10.62 10.85 10.16 10.01 and 9.48 9.55 9.54 9.62 9.60. Degradation over
    calls is real for replay=1 in one pass but not reproducible; the copy removes it in pass 2 only; neither beats the
    direct path (same root cause as P4: ~1 us more GPU time per indirect command). Verdict: replay stays opt-in (0 / 1
    / 2), default 0; iPhone A/B skipped (the Mac margin is 2-15 % the wrong way and P4's iPhone result was also a loss)
  - Search online first: cubecl Metal ICB replay issue/PR, Apple ICB docs + MTLResidencySet, WWDC "Modern rendering with
    Metal" ICB sections, game-engine ICB reports on M-series
- [x] I4.17 Faster decode attention at long context: K/V through threadgroup memory with 16-byte double-buffered loads,
  per-device tuning (MLX tracker: 1.5x vs direct-to-register on M1; register-pressure bound on M1/M2)
  - Search online first: MLX sdpa_vector issues (2-pass, staging), llama.cpp kernel_flash_attn_ext_vec, FlashDecoding /
    FlashInfer decode kernels
  - Done 2026-11-12, no change (docs/impl-notes/research-decode-attention.md): research (MLX sdpa_vector / PRs 4077,
    4294, 4685 / issue 3837; llama.cpp fa_vec + PRs 25750, 30728; FlashInfer; FlashDecoding) -> ours already has the
    4-key load batching, tile softmax, contiguous splits and duplication-free GQA. Mac (30-core M2 Max) in-model per
    kernel: keys / split 32-2048 and 11 / 19 splits all slower than auto (16 splits); UN 2 / 8 slower than 4;
    combine fusion already measured 0 % (I2.12). Disassembly (metal-tt + applegpu): hd128_g2 59 registers, 0 spills,
    so the staging evidence (issue 3837: a spilling kernel) does not apply -> staging not built. iPhone GPU: attention
    at 103-108 GB/s at C >= 4096 = its GEMVs' bandwidth (nothing left). Mac room: ~40 us / layer at C = 15600 only
    (307 vs 375 GB/s)
- [x] I4.18 (deferred, numbers below) 11-bit weight format ("base exponent + 3-bit offset", ZipServ ASPLOS '26; entropy 10.55 bit vs w12's 12):
  numpy coverage on the 196 LM matrices (1409 M weights), best window of W consecutive exponents per matrix: W = 7:
  97.0 % (61 escapes / 2048-weight row: corrections ~245 B vs the 256 B a bit saves -> nothing), W = 8: 98.46 % (32
  escapes / row: net ~0.5 bit / weight = −4 % LM bytes, but 10x today's corrections per row), W = 9 / 10: 99.19 / 99.55 %
  (needs 4 bits). Net for decode: maybe −2..−3 % on the bus-bound iPhone for a new format on both devices (days) ->
  deferred; revisit only if decode bytes become the top iPhone item
  - Search online first: ZipServ paper + code, NyoomFloat12, DFloat11, ZipNN exponent statistics
- [x] I4.19 Profiling tools: register-count band in `metal stats` (published M1 table: maxTotalThreadsPerThreadgroup ->
  registers), native disassembly via dougallj's applegpu on the extracted applegpu_g14 slice; iPhone occupancy /
  register-pressure counters via xctrace
  - Search online first: dougallj/applegpu, philipturner metal-benchmarks register table, Apple tech talk 10580, xctrace
    Metal counters, gputrace replay tools
  - Done 2026-11-12: `prof-lokinfer metal regs [FUNC ...]` (metal-tt -> applegpu disassembly: GPRs, half registers,
    spill ops, instructions, register-limited vs actual max threads; docs/profiling.md). All 385 kernels in 2.5 min:
    343 disassembled (41 = Apple10-only tensor kernels), 10 spill (steel 64x64x16_1x2 tiles 91-200 spill ops at 124
    GPRs: explains their tile-sweep loss; Kokoro wino m4a7n3 39-48); the register band matches every pipeline without
    an explicit attribute. iPhone counters via xctrace: already in `trace -t gpu-counters`
- [x] I4.20 maxTotalThreadsPerThreadgroup as an autotune dimension (occupancy / register budget hint; the w12 GEMVs set
  none)
  - Search online first: WWDC23 / tech talk 10580 on register budget, MLX kernel attributes
  - Done 2026-11-12, no change: every attribute in our kernels already equals the launch size (MLX's pattern); without
    one the compiler takes the registers it needs (decode attention 59 GPRs, 0 spills); the spilling kernels are at
    124 of 128 GPRs with 64-128-thread attributes (no budget left to give); Apple10 allocates registers dynamically
- [x] I4.21 Signed-index / vector-load audit of the w12 loaders and x loads in the AIR (Apple: uint indexing can block
  vectorized loads)
  - Search online first: Apple "Metal shader performance" docs on index types, AIR load widths
  - Done 2026-11-12: Apple (WWDC16 session 606): a device-memory offset must fit a signed int for the hardware address
    path; uint / 64-bit offsets make the compiler compute addresses in ALU. Changed: w12 GEMV inner loop (weights + x
    loads) and the lko_flash K / V tile loads to int offsets (all sizes < 2^31). w12 GEMVs: −2-3 % instructions in
    all 48 variants, decode C=480 3 / 3 pairs faster (−0.1 to −1.4 % e2e); prefill 300 s attention −5.2 / −2.3 %
    (2 pairs). Decode attention (already 8-byte vector loads): 59 -> 56 GPRs, time in noise -> reverted. AIR vector
    widths: every hot loop already loads half4 / uint4 / uint2 (air-stats + disassembly: device_load counts = vectors)
- [x] I4.22 Idle / residency for the app: add the direct-path pipelines' resources to the residency set, bench with idle
  gaps, keep-warm during sessions (llama.cpp re-requests residency every 5 ms)
  - Search online first: llama.cpp ggml-metal residency thread, Apple GPU power-state / idle latency reports
  - Done 2026-11-12 (Mac; iPhone tests pending): llama.cpp's keep-alive (ggml-metal-device.m: a heartbeat thread
    re-requests residency every 5 ms for 180 s after the last graph; PR 17766: macOS unwires idle residency sets after
    ~1 s, M2 Ultra decode 192 -> 300-1377 ms; PR 24074: 5 ms only for faster exit). Ours measured first: Qwen decode
    C=480 after a 0.2 / 2 / 5 s pause: first call 11-14 / 44-97 / 81-108 ms (warm 9.3), the next calls normal.
    Built `gpu.keep_alive_s` (process, default 180; heartbeat skips a beat while the context mutex is held; MTLResidencySet
    documents no thread safety) + requestResidency at context creation: after 5 s 96 -> 40-48 ms, 2 s ~unchanged
    (44-51), 0.2 s unchanged. The rest (~35 ms once per idle gap) is the GPU waking: only an app-side warm-up submit
    would hide it (E2E, out of this guide's scope -> phase 3 note)
- [x] I4.24 Mac direct 12-bit GEMM (simdgroup_matrix, <= 50 rows today): MLX's staged schedule - the next K step's raw
  hi / lo words fetched into registers before this step's MMAs, unpacked into the other half of a double-buffered
  threadgroup tile after them, one barrier per step. Our Mac direct kernel's gap to f16 is loads, not unpack ALU
  (M = 401: 4.07 vs 3.77 ms with a plain bit copy vs f16 2.60); a win would move the direct / unpack crossover above
  50 rows (prize up to ~8 % of prefill GEMM time). The iPhone tensor-op version (I4.14) lost on 16-row fragments
  - Search online first: MLX quantized_nax.h QuantizedBlockLoaderStaged / qmm_t_nax_staged_impl, MLX quantized.h
    QuantizedBlockLoader, llama.cpp kernel_mul_mm (dequant into threadgroup), CUTLASS mixed-input pipelining (sm80
    multistage) for the schedule
  - Done 2026-11-12/13, no gain, removed: register prefetch (fetch() of step k + 1's raw words before step k's MMAs,
    store() unpack after the barrier; +3-7 GPRs, 0 spills). LM-layer workload: direct / unpack ratio at 50-200 rows
    0.63-1.05 (was 0.85-1.14), but in-model it does not hold: prefill 5 / 10 s with the direct path up to 150 rows
    GPU busy +7.3 / +14.6 % (overhead --ab), and prefill 2 s (the <= 50-row direct path) prefetch on vs off, 3
    alternating pairs: 45.7 / 41.8 / 38.7 vs 42.7 / 40.6 / 37.7 ms (+3-7 %). The layer workload (one layer, weights
    cache-warm) overstates direct-path wins: decide w12 path rules in-model only
- [x] I4.25 Lossless KV options (user 2026-11-13: lossless only), 2026-11-13: head-major layout (address-only
  prototype in lk_f16o_attn_decode, A B A): within noise at C = 480 / 4096 / 15600 -> not built; f16 exponent
  coding ceiling measured on real KV (s111): exponent entropy K 3.03 / V 2.65 bits, mantissa 9.97 / 10, GAAC-style
  1.11x, zlib byte planes 1.13-1.16x -> <= ~4 % per step at C = 15600 only, parked; paged KV not applicable; KV-write
  fusion bounded <= 1.5 % (I2.4). Write-up: guide-details "Use more optimal KV Cache"
  - Search online first: GAAC (arXiv 2610.38210), SplitZip (2605.01708), DFloat11, ZipServ, LEXI, mlx-lm cache.py
    layout, llama.cpp KV layout (done)
- [x] I4.26 Encode-time audit across models (guide section 1, 2026-11-13): profiler summary encode_ms /
  encode_us_per_kernel (printed by `prof-lokinfer run`); Mac GPU: Qwen 1.3-1.5 us per kernel (decode 0.26 ms per
  call), GPT-2 3.1, Kokoro 2.8 (MPS GEMMs 8-11 us each), ResNet-18 1.1; CPU sample of a decode loop: time in GPU waits,
  encode code not hot; <= 2 % of every call and overlapped -> no rewrite
  - Search online first: Metal per-dispatch encode cost reports (MLX / llama.cpp dispatch overhead), Apple "Metal
    best practices" encoder reuse (done: nothing beyond what we do)
- [x] I4.27 Profiler FLOPs of rmsnorm_gemm*_ss ops took the wrong input (showed 0 TF/s and "mem-bound" in every Qwen
  prefill profile since the _ss ops; SOL % / headroom of those ops were wrong): fixed + test (2026-11-13)
  - Search online first: n/a (tooling bug)
- [x] I4.28 Device standing check (2026-11-13): iPhone decode C = 480 96 % SOL (done), prefill 30 s GEMMs ~72 % of
  peak; Mac decode: ~5-7 us per dependent dispatch (I4.35 microbench; first estimate ~17 us was wrong) x ~200 = most of the remaining gap, no Metal PDL equivalent (documented,
  not pursued: flag-wait emulation = megakernel territory)
  - Search online first: CUDA programmatic dependent launch, Metal concurrent dispatch / barrier semantics (done)
- [x] Watch (2026-11-13: FIXED, 30 / 30 runs pass vs 3 failures in 21 before; cause found: the ORACLE (basic kernel, 256-row chunks, ~138 ms each) hits "GPU timeout" in 2 / 15 and 1 / 6 runs, not the optimized kernel; oracle chunks 64 rows (~47 ms): 15 / 15 + 15 / 15 pass): tests/kernels/test_f16_fused_gpu.py::test_attention_gqa_opt[22048-20000-2048-16-8-128] failed once in
  the 2026-11-13 full tier (8.4 min, busy GPU), passed 2 / 2 alone right after; kernel unchanged since the morning. If
  it fails again, capture the error message (tolerance vs non-finite) before anything else
  - Search online first: n/a (test flake triage)
- [x] Optimization diaries (user 2026-11-13): docs/optimization-diaries/ (README = concept; 7 diaries seeded from
  today's and earlier recorded experiments); rule in CLAUDE.md + memory
  - Search online first: n/a (process)
- [x] Merge the two 12-bit planes (2026-11-13, research-dequant-gemm-prefill.md #1): test-only merged plane (32-weight
  groups: 32 hi + 16 lo bytes, same vector loads, one stream) in the Mac direct GEMM loader, standalone Swift timing
  of the real kernels (scratch mg/mgbench.swift, alternating x8): 36 shape / tile cases (qkv, gate|up, down; 16-401
  rows; 32x32x64 / 64x32x64) 0 to +1.5 % (two -1.4 / -2.1 % noise points) -> no gain, reverted; the direct GEMM's
  load limit is not the two streams. Retry only with a different loader (fewer instructions per weight, #5)
  - Search online first: Marlin / Machete pre-shuffled layouts, MLX single-plane 4-bit loaders (#3584) (done)
- [x] I4.32 (2026-11-13: bounded: encoder + generate sharing an arena saves <= ~56 MB (~2 %), no time -> do it in phase 3 with the SpeechToText API) Multi entry-point graphs: revisit (guide-details "Support optimized multi graph" is thin): find a model /
  split where several entries save memory or time (prefill / decode graphs with a shared arena, encoder + LM in one
  executable), measure, improve; then complete the section (design, blockers, numbers)
  - Search online first: MLX / llama.cpp / ExecuTorch multi-method programs (ExecuTorch `method` API), TensorRT
    multiple optimization profiles, ONNX Runtime multiple sessions sharing initializers
- [x] I4.33 (2026-11-13: w12 unpack scratch 0 rows at M = 1 (Qwen decode plan 48 -> 0.27 MiB); arena slack only from the second regrowth (arenas Qwen prefill 88 -> 56, Kokoro 126 -> 86, ResNet 18 -> 11 MB, same speed); profiler per-pool arena accounting fixed; no kernel-internal allocations left) Scratch buffers: revisit (thin section): audit every kernel for remaining internal allocations / private
  buffers (audio_cnn 86 MB, Kokoro, GPT-2), try moving them to the planner where memory or time can be saved, measure;
  complete the section
  - Search online first: TensorRT / cuDNN workspace APIs, PyTorch inductor workspace handling, MLX / llama.cpp scratch
    (ggml graph allocator) designs
- [x] I4.34 (2026-11-13: real prefill GEMM with padded lda / ldb / ldd 8 / 32 / 64 halves, 16 cases: never faster, 16 B +0.5-4 %, 64-128 B neutral / up to +2.3 % -> no padding API; iPhone not measured) Buffer padding / alignment: revisit (thin section): research other frameworks' padded-stride APIs, test
  padded row strides on our GEMM / attention inputs (bank / cache-line effects) in-model, build the API if any case
  wins; complete the section
  - Search online first: CUTLASS / cuBLASLt leading-dimension alignment rules, MLX array strides + steel aligned
    paths, llama.cpp tensor padding (GGML_PAD), Apple Metal buffer alignment guidance
- [x] I4.35 (2026-11-13: microbench: dependent-dispatch cost ~5-7 us (bare GEMV 4.1 us + bytes / 392 GB/s serial, ~0 concurrent); the in-model excess is the ops' extra dispatches, already attacked by I3.7 / I2.12 (lost); no Metal overlap for dependent dispatches -> closed) Small fused "megakernel" pieces only (guide: no full-block megakernels): look for 2-3-kernel fusions on
  the decode chain where a persistent / fused kernel could hide the ~17 us per-GEMV fixed cost; measure; complete the
  section
  - Search online first: Hazy Research no-bubbles megakernel, Mirage persistent kernels, FlashInfer persistent
    decode, Apple-GPU forward-progress guarantees for in-kernel waits
- [x] I4.36 (2026-11-13: only Kokoro has breaks; its 8.2 ms GPU idle is one 7.8 ms gap = the CPU duration LSTMs (6.6 ms), already direction-parallel -> bounded, no change; diaries kokoro-f32-mac-gpu.md, qwen mac) Graph breaks / dynamic shapes: revisit (thin section): audit Kokoro, GPT-2 and the other models' graphs
  for breaks / data-dependent shapes, fix what is fixable, measure; complete the section
  - Search online first: torch.compile graph-break docs / dynamic shapes (symbolic shapes), TVM Relax dynamic shape,
    MLX shapeless compile
- [x] I4.37 (2026-11-13: load 45-68 ms but first call +90-280 ms = the residency commit of the weights (per byte:
  ~240 ms / 2.6 GB, buffer count irrelevant) -> `gpu.resident_at_load` (default on): Qwen first call 300 -> 48 ms, load
  60 -> 310; GPT-2 / Kokoro first call 118 -> 51 / 141 -> 92. Left: ~27 ms once per process on Qwen's first call
  (pipeline JIT vs first-use allocations: unresolved -> I4.39); diary runtime-gpu.md) Init time: revisit (thin section): measure load / first-call / init per model and device, move remaining
  work to init or offline, measure; complete the section
  - Search online first: MLX / llama.cpp model load optimizations (mmap, lazy init), Metal pipeline caching
    (MTLBinaryArchive), ONNX Runtime session-creation optimizations
- [x] I4.51 (DONE 2026-11-14 via I4.54: f16.attn_decode_pos_free; replay = 2 still wrong, not needed) (2026-11-14, found in I4.50) gpu.replay records host-side values read from inputs: a GPU kernel whose
  encode reads an input tensor's data (attention_qkv_opt / attention_gqa_opt read pos -> splits, chunk) replays the
  recorded value; Qwen3-ASR e2e under gpu.replay=1 gave a wrong transcript (10 vs 21 tokens). Fix: mark such ops
  (kernel flag "reads input data on the host") and make the model ineligible, or key the recording on those values.
  - Search online first: Metal indirect command buffer docs (what can change between executions), MLX / llama.cpp
    graph-capture rules for data-dependent launch params (CUDA graphs: kernel node param updates)
- [x] I4.50 (DONE 2026-11-14 01:27: all 25 iPhone GPU cases on results.html ahead of llama.cpp and MLX Swift, rows recorded, docs/models/qwen3-asr.md "vs llama.cpp and MLX Swift on the iPhone GPU"; 2026-11-13, user: "now do the same thing but on the iphone", "beat them all" incl. MLX; f16 like-for-like)
  Qwen3-ASR iPhone GPU fastest in EVERY results case (results.html, all implementations). Start: 14 of 25 losing (decode
  all, e2e all to llama.cpp / MLX Swift, prefill 2 / 30 / 60 s to MLX Swift). Done so far: decode stack ks8x1 + one-pass
  rms + K-split LM head + NE = 4 attention made iphone-gpu defaults (decode -0.6..-1.2 %); on-device greedy loop
  (server message Greedy, feature "greedy"; the bench's e2e uses it): e2e 5 / 30 s 724.7 / 2823 ms, golden, now ahead of
  MLX Swift 749.8 / 2940.7 and llama.cpp; MLX source study (agent): its edge is gemm_thin_nax for M <= 64 -> ported as
  lk_f16t_gemm_thin_nt (f16.gemm_thin_max_rows, off by default; A/B pending); decode attention split sweep pending
  (long-context decode vs llama.cpp 34.07 ms at 111 s). Tools: bench/llama_compare/iphone_setting_ab.py, iPhone bench
  --set / LOKINFER_BENCH_COOL_S.
  2026-11-14: thin GEMM on (<= 128 rows + SwiGLU split re-tune: prefill 2 s -19 %); decode 30 s anomaly = a 2.4-3.4 ms
  GPU idle gap after the 2-kernel early commit (CB_TIMES) -> iphone-gpu gpu.early_commit = 16 (decode -2..-10 %,
  prefill 30 s -2.3 %); NE = 4 back off (fused prologue -0.2..-0.4 %); gpu.replay wrong for this model (I4.51).
  Decode 2 / 30 / 111 / 300 s 31.70 / 32.14 / 33.72 / 36.80 ms (A/B) vs llama.cpp 32.30 / 32.78 / 34.07 / 37.18.
  Recorded 01:15-01:25 (cooled, golden): 0 of 25 losing; thinnest decode 111 / 300 s (~1 %), prefill 30 s (2.2 %).
- [x] I4.52 (CLOSED 2026-11-14: superseded by I4.53-I4.60; the remaining iPhone margin work is I4.60f) (2026-11-14, user: "if you finish just try to optimize even more") Widen the thin iPhone GPU margins: decode
  attention at long context (90 % of peak at C = 4860, 5.8 ms), the qkv one-pass rms GEMV (87 % of peak: try 2 rows per
  threadgroup, f16.gemv_nk_rms = ks8x2), prefill 30 s.
  - Search online first: llama.cpp flash_attn_ext_vec (nwg / nsg choice for long KV on Apple10), MLX sdpa_vector_2pass
    (blocks per head at long context), Apple GPU bandwidth tuning posts (bytes in flight per core)
  - 2026-11-14 01:28–01:40 tried, no gain: rms GEMV ks8x2 / ks4x2 (-0.2..+0.3 %), decode attention nsg 4 with key
    splits auto / 152 / 64 (-0.1..+0.7 %). Next: prefill 30 s (MLX split-K on the tensor path for down at T >= 401).
- I4.61 (Mac CPU decode vs llama.cpp) moved to [todo-lower-priority.md](todo-lower-priority.md) (L1) on 2026-11-14.
- Order for I4.53-I4.60 (2026-11-14, user: "reorder ... more likely to work / get us there faster"; Mac first, cheap
  and high-information first, baselines before the kernel work they can redirect):
  1. I4.56 re-tune Mac settings (machine time only, runs in the background of 2-3; gives a clean base to compare with)
  2. I4.53 iPhone encode QoS (already coded: one deploy + A/B)
  3. I4.60a MPS / MPSGraph kernel microbench, Mac then iPhone (existing harness; says which shapes Apple wins)
  4. I4.60e Core AI GPU Qwen, Mac then iPhone (the closed-source baseline most likely to beat us: per-step overhead)
  5. I4.54 replay done properly (iPhone decode; same per-step-overhead theme as 4)
  6. I4.55 Mac decode dispatch count
  7. I4.60b Qwen directly in MPSGraph
  8. I4.57 iPhone prefill GEMM at large M (continues I4.52)
  9. I4.58 Mac prefill attention vs MLX
  10. I4.59 compile-time shapes
  11. I4.60c Core ML GPU (older stack, superseded by Core AI: last)
  I4.60d (analyze + beat back) follows every baseline step that finds a loss, before moving on.
- [x] I4.53 (DONE 2026-11-14: QoS has no effect on the iPhone (-0.6..+0.1 %); closed, setting kept) (2026-11-14, user: "do that ... go ahead": revisit list) iPhone encode thread priority + encode cost: the
  server's encoding thread has no QoS set; the 2x-slow-encode processes (I4.50) were never explained. Set
  USER_INTERACTIVE on the thread that encodes, measure CPU encode per kernel on the phone, CB_TIMES gaps on every case
  (prefill, encoder too), A/B early_commit again.
  - Search online first: Apple "Tuning your code's performance for Apple silicon" (QoS -> P/E cores), Network.framework
    / dispatch queue QoS inheritance, llama.cpp / MLX encode thread priority, WWDC "Optimize for Apple silicon" P/E cores
  - 2026-11-14 07:34: `gpu.encode_qos` setting built + Python test (7 passed); a Mac Python main thread is already
    user-interactive (0x21), so it only matters on the phone: the A/B waits for iPhone access (phone taken 07:34).
- [x] I4.54 (DONE 2026-11-14: f16.attn_decode_pos_free makes replay correct; replay still slower: Mac +2.7..4.7 %, iPhone
  +0.6..1.3 % -> off) (2026-11-14, revisit) Replay done properly (guide "Experiment more with Apple replay"; builds on I4.51): size
  decode attention splits without reading pos on the host (from capacity or on the GPU), make replay correct, then
  A/B replay 1 / 2 vs early_commit 16 on the iPhone and Mac (decode + prefill), transcript checked in the same run.
  - Search online first: Metal ICB docs (what may change between executions), cubecl PR 1962 (driver ICB slowdown)
    on iOS 27, CUDA graphs kernel-node param updates / llama.cpp CUDA graph rules for data-dependent params
- [x] I4.55 (DONE 2026-11-14: bounded by deletion, only the combine dispatch is worth > 1 % (<= 3 %), parked) (2026-11-14, revisit) Mac decode dispatch count: ~200 dependent dispatches x ~5-7 us (I4.35), old fusion
  bounds used ~1 us. Count kernels per layer now (f16), bound each removal timing-only (rmsnorm left before GEMVs,
  residual into next norm, attention combine), build what bounds >= 1 %.
  - Search online first: llama.cpp ggml-metal fusion list (rms_norm+mul+add, mul_mv fusions), MLX fused decode
    kernels, SGLang / vLLM decode fusion passes (allreduce+rmsnorm, add+rmsnorm), FlashInfer fused add-rmsnorm
  - 2026-11-14 bounds (LOKINFER_DEBUG_SKIP_KERNELS): combine dispatch -1.1..-3.0 % (C 58..4860), LM head -14 %
    (bandwidth floor), attention -3..-18 %. Only the combine is removable (<= 3 %, earlier fusion attempt 0 %): parked.
- [x] I4.56 (DONE 2026-11-14: per-graph steel tile threshold + encoder CNN batch 16: encoder -2.8..-6.7 %, prefill 111 s
  -5 %; all other Mac defaults confirmed) (2026-11-14, revisit) Re-tune every Mac Qwen setting with f16 weights + the cool-down (old verdicts were
  w12-era, no cool-down): GEMV shapes, kps, split thresholds, steel tiles / split-K, attention rules, via autotune.
  - Search online first: MLX / llama.cpp GEMM tile choice for M2 Max (steel bm/bn/bk per shape, mul_mm),
    autotuning noise handling (Triton autotune / CLTune / Kernel Tuner thermal notes)
  - 2026-11-14: prefill tiles / split-K (7 variants), f16.steel_big 32x32 in-model, decode NE4 / nsg4 / commit growth 0:
    every default confirmed (diaries: qwen3-asr-f16-mac-gpu.md, kernel-f16-gemv-gemm.md). Encoder settings not yet re-run.
- [x] I4.57 (DONE 2026-11-14: tensor split-K built + tested, no gain (+0..+1.4 %), off) (2026-11-14, revisit) iPhone prefill GEMM at large row counts: port MLX's full NAX tensor GEMM structure
  (steel_gemm_fused_nax, split-K for down at T >= 401) beyond the thin port; target prefill 10-300 s vs MLX.
  - Search online first: mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h + nax.h, MLX matmul.cpp
    NAX dispatch rules, Metal 4 tensor ops (matmul2d) guidance, llama.cpp Metal tensor-API mul_mm PRs
- [x] I4.58 (CLOSED 2026-11-14: counters vs MLX (same occupancy, our F32 utilization 57 vs 70 %); overhead cuts + fast
  exp2 tried: no gain, reverted; bounded <= 0.6 / ~1.5 % e2e prefill; kernel-prefill-attention.md) (2026-11-14, revisit) Mac prefill attention vs MLX steel (12-19 % slower per layer at T 401 / 2048):
  counters side by side before another variant.
  - Search online first: MLX steel_attention.h (latest), metal-flash-attention, MLX attention PRs since 2026-10,
    FlashAttention-2/3 scheduling notes for causal tiles
  - 2026-11-14 bound: attention is 3 % of prefill 30 s and 12.5 % of a 2048-row chunk -> MLX's lead is worth <= 0.6 /
    ~1.5 % e2e prefill: deprioritized (after the iPhone items).
- [x] I4.59 (CLOSED 2026-11-14 by bound: the decode GEMVs already run at 342-395 GB/s of a ~400 GB/s measured peak
  (mps_vs_ours.swift) and the K-split GEMV does one K iteration per thread at K = 2048: compile-time K can't buy more
  than a few % of a GEMV; decode attention takes HD as a template already) (2026-11-14, revisit) Compile-time shapes in hot kernels: decode GEMVs / attention with K / head_dim as
  constants (function constants or templates) where they are runtime today; check with `prof-lokinfer metal regs`.
  - Search online first: Apple "Metal function specialization" (function constants vs templates), llama.cpp ggml-metal
    function-constant use (FC_mul_mv), MLX JIT kernel specialization
- [x] I4.60 (DONE 2026-11-14 17:07: all sub-items closed; lokinfer ahead of MPS / MPSGraph / Core AI / Core ML in every Qwen GPU case on the Mac and the iPhone, MPS used only for iPhone >= 1024-row LM GEMMs after own attempts failed; playbook docs/impl-notes/beating-apple-gpu-stack.md) (2026-11-14, user: "explore CoreML, MPSGraph, MPS"; GPU only, no ANE) Apple's closed-source GPU stack vs
  lokinfer on Qwen3-ASR f16, Mac + iPhone. Three questions, in order: (1) can a Qwen built with MPSGraph / Core ML
  (GPU compute unit) beat us on some cases (prefill / decode / encoder / e2e, results.html case list)? (2) can MPS /
  MPSGraph kernels beat ours on some Qwen shapes in a microbench? (3) where they win: analyze (profile, counters,
  disassembly of their pipelines) and do better to beat them back. Same rules as I4.48 / I4.50: f16 like-for-like,
  same inputs, golden transcript / logits checked, cool-down, interleaved A/B (docs/impl-notes/beating-llama-cpp.md).
  - [x] I4.60a (DONE 2026-11-14: Mac microbench: ours ahead of MPS everywhere and of MPSGraph up to M = 1000, MPSGraph
    +3..10 % at M = 2048; iPhone in-model via f16.mps_gemm_min_rows: MPS >= 1024 rows -0.9 / -1.4 % on prefill 111 / 300 s,
    401 rows +4 %; the Swift microbench itself is Mac-only) MPS kernel microbench (cheapest first): MPSNDArrayMatrixMultiplication / MPSMatrixMultiplication f16
    (f32 accumulate where selectable) on the Qwen GEMM / GEMV shapes (decode M = 1, prefill M = 50-2048; qkv, o,
    gate|up, down, LM head; encoder shapes), MPSGraph scaledDotProductAttention for decode / prefill attention shapes;
    cold weights, same command buffers as ours (bench/llama_compare harness style), Mac then iPhone.
    - Search online first: MPS / MPSGraph f16 matmul and SDPA docs (accumulation precision, transposes), WWDC23-25
      MPSGraph sessions (SDPA, quantized matmul, KV cache ops), MPSGraph vs MLX / llama.cpp benchmarks, PyTorch MPS
      backend issues on MPS GEMM speed, tinygrad / ggml notes on MPS kernels
  - [x] I4.60b (CLOSED 2026-11-14 by evidence: Core AI's GPU path is Apple's own MPSGraph build of Qwen3, measured on
    both devices (I4.60e); a hand-built MPSGraph Qwen would measure the same compiler with a less tuned graph) (2026-11-14: largely answered by I4.60e: Core AI's GPU path IS MPSGraph, with Apple's own Qwen3
    authoring + SDPA / RoPE / RMSNorm composites, and it is behind us everywhere; a hand-built MPSGraph Qwen stays
    optional) Qwen3-ASR in MPSGraph directly (Swift / ObjC++ harness, compiled MPSGraphExecutable, fixed shapes per
    case + KV cache as graph inputs): decode step, prefill chunk, encoder; Mac then iPhone; verify vs our golden.
    - Search online first: MPSGraph LLM examples (Apple sample code, WWDC24 "Accelerate machine learning with Metal"
      KV-cache / SDPA / in-place updates), MPSGraphExecutable compile options, mlx / llama.cpp comparisons with MPSGraph
  - [x] I4.60c (Mac done 2026-11-14: lokinfer ahead in every case, rows "Core ML"; iPhone: the app crashed at the first
    prediction, open) Core ML GPU baseline: convert Qwen3-ASR (coremltools, stateful KV cache, flexible / enumerated shapes),
    run with computeUnits = .cpuAndGPU (GPU only path), Mac then iPhone; verify vs golden.
    - Search online first: Apple ML research "On Device Llama 3.1 with Core ML", coremltools stateful models / KV cache
      guide, WWDC24 "Deploy machine learning and AI models on-device with Core ML", Whisper / ASR Core ML ports
      (whisperkit, argmaxinc) GPU numbers
  - [x] I4.60e (Mac + iPhone done 2026-11-14: lokinfer ahead everywhere except iPhone prefill 300 s (Core AI 1512 vs our
    1570 ms); rows recorded on both devices) Core AI GPU baseline (Apple's Core ML successor, WWDC 2026, iOS / macOS 27; found 2026-11-14): convert
    the Qwen3-ASR LM decoder first (torch.export -> TorchConverter().to_coreai(), built-in attention / RoPE / RMSNorm
    ops, f16, GPU), then the encoder; decode step + prefill + e2e, Mac then iPhone; verify vs golden. Third-party
    numbers: Core AI GPU "pipelined" 180 tok/s vs MLX 115 on Qwen3-0.6B (iPhone 17 Pro), 2.47x MLX on an M4 Mac for
    0.6B, ~1.05x at 8B: the lead is per-step overhead on small models = the regime of our Mac decode. Check what
    "pipelined" times (steps overlapped before the token read-back = E2E pipelining, not our synchronous step).
    - Search online first: Apple Core AI docs (AIProgram, AIModel, SpecializationOptions, compute-unit selection, state /
      KV cache), WWDC26 Core AI sessions, github john-rocky/apple-silicon-llm-bench (harness + numbers), Core AI
      custom Metal kernels docs, https://www.infoq.com/news/2026/06/apple-core-ai-wwdc/
  - [x] I4.60f (DONE 2026-11-14 17:02: prefill 300 s 1494.8 ms vs Core AI 1512 (-1.1 %), 111 s 474.5 (was 480.6); own levers on the attention (full-block loads -2.4 %, sg8 -1.8 %) then, on the GEMMs, own levers failed (split-K, swizzle 0 / 2 / 3, 128x128) -> MPS for >= 1024-row LM GEMMs on iphone-gpu (gpu.native_apple_kernels, policy; encoder off: +0.3 %); e2e 111 / 300 s golden with it) Beat Core AI on iPhone prefill 300 s (1512 ms vs our 1570): our long-context tensor-op
    attention is the gap (GEMMs at peak). Done: unguarded full-block K / V loads (-2.4 %, 1537 ms). Next: GQA-paired
    attention (f16.attn_tensor_gqa2): +4..+38 %, opt-in only; 8 simdgroups per attention threadgroup: iphone-gpu default
    (-1.8 %); recorded 1512.5 ms = tie with Core AI. fast::exp2 softmax: no gain (reverted). Tensor GEMM swizzle 0 / 2 / 3: no gain. Next: 128x128 tile at >= 1024 rows; try to beat MPS's GEMM at >= 1024 rows
    on the iPhone with our tensor-op GEMM; if that fails, MPS behind gpu.native_apple_kernels (policy) gives -1.3 % vs Core AI.
    - Search online first: MLX steel_attention_nax.h (aligned paths, split-KV for long keys), FlashAttention-2 / 3 GQA
      packing (q heads of one kv head in one CTA), metal-flash-attention long-context blocking
  - [x] I4.60g (DONE 2026-11-14 16:57: root cause = iOS MPSGraph dynamic-shape bug on the RoPE multiply (cos / sin from arange(q_len), a second `?` dim), not memory; positions from ids' own length + KV cap 5120 + one MLState per case -> runs; iPhone Core ML rows recorded: prefill 2 / 30 / 111 / 300 s 58.6 / 180.1 / 567.2 / 1680.6 ms, decode 2 / 300 s 46.4 / 103.0 ms; lokinfer ahead in every case) Core ML on the iPhone crashed at its first prediction (no crash log in systemCrashLogs: check
    JetsamEvent / memory, model compile on device) -> fix the harness and record the iPhone Core ML rows.
    - Search online first: Core ML stateful model iOS memory limits, MLState on iOS 18+ GPU, coremltools issues on
      large stateful LLMs on iPhone
  - [x] I4.60d (Mac CLOSED 2026-11-14 by bound + attempts: Apple's NDArray matmul (NNA14) wins only bare GEMMs at
    2048 rows (5-8 %); tried and failed: swizzle, 128x64 / 64x128 tiles, own async-copy GEMM (+12..30 %); our steel GEMM
    already has aligned / unguarded tiles (gemm_loop<true, true>) so shape specialization is not the gap; in-model value
    on the Mac: MPS for those GEMMs = -0.3 % at prefill 300 s, 0 elsewhere -> not worth more Mac work. iPhone part
    continues in I4.60f.) For every case / shape where they win: analyze (prof-lokinfer counters / metal regs on our side; Metal
    System Trace + GPU counters on theirs) and beat it back; record their rows on the dashboard like the other
    baselines.
    - Search online first: whatever the analysis points at (their kernel names from the trace; Apple Metal
      optimization guides for that kernel class)
  - Search online first: MLX steel_gemm_thin_nax (local mlx-swift checkout), llama.cpp ggml-metal-tuning.cpp fa_vec_pick
    (Apple10 NE / split choices), Apple Metal 4 tensor API (MPP matmul2d) docs
- [x] I4.48 (2026-11-13, DONE 20:58 on the Mac GPU: method write-up docs/impl-notes/beating-llama-cpp.md, tools bench/llama_compare/; every dashboard case faster than llama.cpp, rows recorded for both with the cool-down; keep optimizing; user: "we should always always beat them", "in any shape", "do better than what they do",
  "I only worry about GPU here"; f16 like-for-like, 12-bit out of scope) Qwen3-ASR GPU (Mac + iPhone) beats llama.cpp in
  EVERY dashboard case. Losing now (f16): Mac decode 2 / 5 s (-9 / -6 %), Mac prefill 2-30 s (-6..-14 %, busy-machine
  record), iPhone decode all contexts (-2..-12 %), iPhone e2e 5-300 s (-5..-20 %). Method (user): investigate them:
  (a) microbench llama.cpp's kernels vs ours on the exact losing shapes (test-backend-ops perf + our op workloads,
  same protocol, also cold-weight), (b) per-step GPU-busy vs wall for both engines (Metal System Trace) to separate
  kernels from runtime, (c) read the source for every difference found, then do better.
  Progress 2026-11-13 18:25-19:06: decode WON. Cold-weight GEMV microbench vs llama's own kernel_mul_mv_f16_f32_4
  (compiled from b12125): it beat all our GEMVs; new K-split lk_f16o_[rms_]gemv_ks (its structure) -3..-10 % vs it.
  Defaults now: Qwen GPU LM weights [N, K] ("nk"), mac-gpu f16.gemv_nk = ks8x1, last-layer row pruning (prune_last,
  llama.cpp's qwen3 graph does it; -2..-4 % prefill). Final interleaved A/B (3 rounds): decode -2.5..-12.5 %, e2e 5 / 30 s
  -12..-19 %, prefill 30 s -1..-7 %, prefill 10 s tie (-0.3 / -0.9 %), prefill 2 / 5 s still +4..+7 % behind on some
  stats (heat-sensitive: the M2 Max GPU slows ~14 % after ~1.6 s of sustained load, raw-kernel loop). Tests: nk 330,
  Qwen GPU slow tier 84, prune test 2. Next: prefill GEMM microbench vs llama's mul_mm at M = 50 / 90 / 149.
  19:06-19:33: nk path's missing split SwiGLU fixed (shared encodeSplitSwigluNt); sustained-load slowdown recovers after
  8 s idle -> LOKINFER_BENCH_COOL_S (both harnesses). Cooled A/B, 3 rounds: EVERY measured case won: decode -12..-14 %,
  prefill 2 / 5 / 10 / 30 s -10 / -8 / -5 / -7 %, e2e 5 / 30 s -21 % (docs/models/qwen3-asr.md table). Remaining: encoder
  rows + longer cases (running), then keep optimizing (attention threadgroups at small T, per-shape GEMM kernels).
  19:35-20:05: encoder + 60 / 111 / 300 s cases also won (enc -41..-59 %, prefill -8..-20 %, decode -2.5..-7 %). New
  one-pass rmsnorm+GEMV (lk_f16o_rmsi_gemv_ks, mac-gpu f16.rms_gemv_fused = 2): decode -4 %; golden s2-s111 identical,
  s300 = the documented near-tie. Not kept: attn split sizes, attn prefill nsg, mm_nt_wide, prologue-fused rms.
  20:05-20:45: NE = 4 decode attention (opt-in, M2 +0.5..+1.8 %, iPhone candidate); shifted partial M tile
  (f16.steel_shift_m, mac-gpu default): prefill -7.4 / -5.6 / -2.9 / -1.1 % at T = 50 / 90 / 149 / 401. Dashboard
  re-record of BOTH engines with the cool-down (LOKINFER_BENCH_COOL_S=8, stated in the rows' notes) running.
  21:00-21:45 (after closing): swiglu_split rows<=160, steel_splitk 1024, K-split LM head (all mac-gpu): prefill T 50
  31 -> 27.1 ms over the day; full Mac tier green (3213 / unit / lit). Prefill GEMMs now ~60 % of MMA peak: the next
  lever is a new small-M GEMM kernel design (research-small-m-gemm-apple.md items 1 / 3).
- [x] I4.49 (2026-11-13, done: _consts caches the GPU copy on the np.memmap weight array itself (lives as long as the caller's weights): 3 graphs 6857 -> 6860 MB RSS (was +3.1 GB each), decode unchanged) Memory: two Qwen generate graphs built from the same numpy weights in one process: +3.1 GB RSS
  each (docs said captured tensors are shared by reference) and alternating calls between them ~3x slower; find
  where the copy happens (lk.from_numpy of memmaps? fold arrays?) and share them
  Cause found (2026-11-13): models/qwen3_asr/model.py _consts() calls lk.from_numpy(sd[key], device="gpu") per build:
  a GPU copy of every weight per graph. Fix options: a per-sd constants cache (lokinfer Tensors take no weakrefs, so a
  module-level cache would pin ~3 GB for the process; key it to the sd dict's lifetime instead), or capture the
  memmaps by reference (lk.from_numpy without device + the runtime's no-copy wrap). Only matters for several graphs
  over one weight set in a process (tests, A/B scripts; phase 3 multi-entry captures once).
  - Search online first: none (lokinfer internals: python/lokinfer/graph.py capture path, runtime wrapStorage)
  - Search online first: llama.cpp ggml-metal source (local b12125: ggml-metal-ops.cpp, ggml-metal-tuning.cpp,
    ggml-metal-fusion.cpp, ggml-metal-context.m, kernels/mul_mv*, fa_*), test-backend-ops perf docs, ggml-metal PRs on
    mul_mv / flash_attn_ext_vec tuning for Apple10 (A19/A20), llama.cpp discussions on Apple Silicon decode speed
- [x] I4.46 (2026-11-13, user: "disable them for now and put them behind an option") 12-bit lossless LM weights made
  opt-in: build_generate default "kn" on every device; re-enable with lm_weights="w12" / LOKINFER_QWEN_W12=1 /
  bench --lm-weights w12; test case gpu-w12 (slow tier 56 passed: gpu = kn + gpu-w12). Numbers + how-to:
  docs/models/qwen3-asr.md "12-bit weights (opt-in)"; memory note
- [x] I4.47 (2026-11-13, done: Mac GPU 30 rows, iPhone GPU 25 rows, transcripts golden; table in docs/models/qwen3-asr.md) Re-record the Qwen GPU dashboard rows (iPhone + Mac) with the f16 default (user:
  "update the dashboards with the latest numbers for qwen", "rerun bench if needed")
  - Search online first: none needed (measurement only; protocol in bench_qwen3asr*.py docstrings)
- [x] I4.41 (2026-11-13, done: history from the I2.6 worklog + re-measured: no model has init transforms, GPT-2 multi vs separate no difference; guide-details filled; added because guide-details still said Todo) Support optimized multi graph: write the design alternatives considered and blockers hit in the original I2.6 build, from docs/impl-notes, docs/worklog.md, docs/compiler.md, todo history; leave a narrower Todo for anything never recorded
  - Search online first: MLX mx.compile multi-function / shared constants, ONNX Runtime multiple sessions sharing initializers (session.use_env_allocators / prepacked weights sharing), TensorRT multiple optimization profiles, ExecuTorch multi-method .pte
- [x] I4.42 (2026-11-13, done: P12 worklog record + TVM USMP comparison; guide-details filled; added because guide-details still said Todo) Make compiler aware of scratchpad data: alternatives / blockers of the original P12 scratch feature from worklog / impl-notes / compiler.md
  - Search online first: IREE stream dialect transient allocations, XLA scratch / temp buffer assignment (BufferAssignment), TVM workspace pools (USMP), MLIR bufferization docs
- [x] I4.43 (2026-11-13, done: GGML_PAD / MLX read (size / bounds padding only, no stride padding); C++ port of the padding A/B run on Mac + iPhone: no gain on either; guide-details filled; added because guide-details still said Todo) Support buffer padding: iPhone A/B of padded strides on the real prefill GEMM (or state why it can't be run), and what llama.cpp GGML_PAD / MLX alignment actually do
  - Search online first: ggml.h GGML_PAD + ggml-metal buffer alignment, MLX allocator page / alignment (mlx/backend/metal/allocator.cpp), Apple GPU memory bank / channel conflict notes
- [x] I4.44 (2026-11-13, done: history from the design docs (parametric dims by design, GPU-driven dims dropped 2026-11-02, Qwen N_a via CPU dim.read); guide-details filled; added because guide-details still said Todo) General graph break avoidance: history of the parametric-dimension work that removed earlier breaks (which breaks, when, numbers) from worklog / impl-notes / diaries
  - Search online first: PyTorch dynamic shapes (backed / unbacked symints), TVM Relax symbolic shapes, IREE dynamic dims, XLA bounded dynamic shapes
- [x] I4.45 (2026-11-13, done: init = bindings / views / allocs only in all 11 models; Mac GPU load / first / second call per model (first +8..+47 ms: GPU wake + driver first use); guide-details filled; added because guide-details still said Todo) Init time: per model (GPT-2, Kokoro, ResNet, MobileNet, ...) final-IR audit of work done at load vs first call (init graph, constant folding, hoisted work), load / first-call / steady numbers on the Mac
  - Search online first: ONNX Runtime session init / graph optimizations at load, TensorRT engine build vs deserialize, Core ML model load / first prediction latency (specialization), MLX lazy init
- [x] I4.40 (2026-11-13, done: fresh LokiHost process, 0.4 s gaps: first call 52 / 34 ms vs 33-34 for any call
  after 0.4 s idle and 25.9 back-to-back -> no Mac-style wiring cost on the phone; a C = 1 warm-up (38 ms) leaves the
  first real call at 40.7 ms (first use of its 55 MB KV) -> warm-up is a Mac-only fix; iPhone diary) iPhone side of
  I4.39: fresh-load first call vs steady on the phone (Qwen decode
  C = 480), and whether a throwaway C = 1 call at load removes it there too; numbers into the iPhone diary
  - Search online first: ebiten issue 3866, kapitsa PR 206 (iOS / macOS 27 wiring on first use), Apple forum threads on
    first MTLCommandBuffer latency on iOS
- [x] I4.39 (2026-11-13, done: Metal System Trace of a fresh-process first call (xctrace --launch): the GPU work is
  18 ms, the rest is driver "Wire Memory" at submit: 92 + 364 + 364 + 272 MiB (~1.06 GiB, 26-57 ms each) of
  driver-internal memory beyond the 2.6 GB of weights, one chunk per command buffer; not moved by one or five extra
  submits at load, by anonymous instead of file-backed weights, by replay off, or by separate size-capped residency
  sets for the weights (MLX PR 4211 / slipstream split, tried and reverted). A throwaway call on a C = 1 KV cache at
  load takes all of it: next real first call 66-70 -> 12 ms (= any call after 0.4 s idle). Generic runtime warm-up
  can't pick valid inputs (Kokoro's dim.read) -> phase 3 SpeechToText load does it; runtime-gpu.md diary) The ~27 ms
  once-per-process cost of Qwen's first call (after gpu.resident_at_load): find whether it is
  pipeline JIT (then a Metal 4 archive: MTL4Compiler + MTL4PipelineDataSetSerializer -> MTL4Archive) or first-use
  allocations (arena, the 55 MB KV wrap); Instruments time profile of a cold first call
  - Search online first: Apple "Using the Metal 4 compilation API", MTL4Archive / MTL4PipelineDataSetSerializer docs,
    forum thread 856142 (serializer crash with many threads), WWDC20 10615 / WWDC22 10102
- [x] I4.38 (2026-11-13: all models' unfused memory-bound kernels bounded: Kokoro transform / stats settled by earlier measurements, GPT-2 bias_gelu needs steel (loses ~27 us / GEMM to MPS), CNNs < 0.15 ms -> nothing to build; table in guide-details) Kernel fusion (general): revisit (summary-only section): re-run the adjacent-pair audit on the current IR of
  all models (not only Qwen), try the best candidates, measure; complete the section with the method
  - Search online first: TVM / XLA fusion heuristics, torch inductor fusion decisions, llama.cpp fused ops list
- [-] I4.23 DECLINED (user 2026-11-13: no lossy conversion at this stage) 8-bit KV cache (dequant in attention; every engine ships it; ~−18 % decode at 15.6k, half the KV memory):
  LOSSY -> needs the user's precision decision before any work
  - Search online first: vLLM / TensorRT-LLM fp8 KV, MLX quantized KV cache, llama.cpp q8_0 KV + flash-attn, accuracy
    studies on KV quantization for ASR / small LMs
- [x] I4.9 (bounded 2026-11-13, not built: timing-only build of the f16 SME2 panel without its in-loop zips (= what
  pre-packing would remove; verified live on the phone: GEMM tests fail with it), iPhone CPU prefill 30 s, SME2 at
  every row count: 1542 ms without zips vs 1514 with (sgemm 1079-1183, the rule ~ sgemm): the zips cost nothing
  measurable, so pre-packing cannot close the ~30-45 % gap to Accelerate at >= 149 rows; rule unchanged) Our SME2 GEMM at >= 149 rows: pre-pack weights into k-pair interleaved panels (no in-loop zips), measure
  vs Accelerate sgemm
  - Search online first: KleidiAI kai_matmul_clamp_f16_f16_f16p SME2 kernels + its packing (x16p2vlx2b), Arm "Hello
    SME" streaming-mode costs, MpGEMM paper (arXiv 2512.21473) packing, Jena SME GEMM pages
- [x] I4.3 Shader math mode (per-step search: Apple MTLMathMode docs, Dawn relaxed-math change, llama.cpp #14528 safe
  quantize kernels, MLX #3592): f16_fused.metal safe+contract(off) vs relaxed+off vs relaxed+fast, GPU busy, 2
  alternating passes on decode / prefill 2 s / 30 s / enc 30 s: no consistent winner (pass-to-pass flips) -> safe
  kept (precision: precise exp / RoPE angles / -inf softmax init)
- [x] (see I4.1 above) Research pass for every phase-2 section (the guide's "search online" ~15x; done 7 lookups): one report per
  topic in docs/impl-notes/research-*.md, then new todo items from them
  - Search online first: vLLM, SGLang, ThunderKittens, FlashInfer, MLX, llama.cpp, MPSGraph, metal-flash-attention:
    their kernels, fusion lists, KV layouts, replay / CUDA-graph usage, issues and posts on Apple GPU performance
- [x] I4.2 (done: research-attention-kv-fusion.md section 2, 5 engines vs ours; the two fusions we lack are bounded, I2.4 / I4.4) Fused-kernel list of Qwen3 (or Qwen2 / Llama) in llama.cpp, MLX and vLLM vs ours: imitate their fusions
  - Search online first: llama.cpp graph dumps / GGML_SCHED debug output, MLX compile graphs, vLLM fused ops
    (fused_add_rms_norm, rotary + cache write, silu_and_mul), TensorRT-LLM plugin list
- [x] I4.3b (2026-11-11; research: WWDC23 10127 "Optimize GPU renderers" on function-constant specialization; no
  published -Os/-O2 data found) Metal optimization level A/B, 2 alternating passes, GPU busy on decode / prefill 2 s /
  30 s / enc 30 s: -O3 (ours) best or tied, -O2 equal to +17 %, -Os 3-4x slower -> -O3 stays. Function constants vs
  templates: our hot kernels are already template-specialized (remaining runtime branches: epilogue flags, edge
  checks; no evidence of a cost there) -> not pursued. Shader compile options: MTLMathMode / fast-math off vs on, optimization level, function constants vs
  templates on the top kernels (steel GEMM, w12 GEMV, flash attention), measured
  - Search online first: Apple Metal compiler options docs (MTLCompileOptions mathMode / mathFloatingPointFunctions),
    WWDC shader-performance sessions, MLX / llama.cpp compile flags, posts on Metal fast-math performance
- [x] I4.4 (bounded 2026-11-13, not built: Mac prefill 30 s = 95 % GEMMs at ~7.7 / 10 TF/s; MLP intermediate round
  trip <= 0.5 %, qknorm_rope_kv 0.3 %; DeepFusionKernel is decode-only, vLLM keeps prefill rope / cache separate.
  Guide-details MLP + attention sections) Whole-MLP kernel (gate|up + SwiGLU + down) for prefill shapes; RoPE + KV write + attention fused (prefill)
  - Search online first: fused MLP kernels (FlashInfer, Liger, TensorRT-LLM fused MoE/MLP), fused RoPE + cache-write
    kernels (vLLM rotary_embedding + reshape_and_cache, FlashInfer append_paged_kv_cache), MLX fast.rope
- [x] I4.5 (done through I4.16, 2026-11-12: research-runtime-replay-concurrency.md; cubecl's ICB copy fix built as gpu.replay=2: bit-identical, no win, opt-in; guide-details replay section) Replay revisited with an online deep dive (ICB / Metal 4 command reuse for LLM decode)
  - Search online first: Metal indirect command buffers for ML (MLX / llama.cpp issues), Metal 4 MTL4CommandBuffer
    reuse, CUDA graphs for decode in vLLM / llama.cpp CUDA backend (bucketing, pointer updates)
- [x] I4.6 Native API loads the per-model / device runtime_options.json (C++ API + the app's Kokoro / later Qwen path)
  - Search online first: how MLX / llama.cpp / ONNX Runtime ship per-device tuned configs (ORT session options files,
    llama.cpp per-device params)
  - Done 2026-11-12 (docs/runtime.md "Per-model settings in the model file"): .lkm v4 string metadata; save(...,
    runtime_options=) stores the per-device settings; Executable::create applies this device's under the caller's
    (RuntimeOptions::modelSettings = false to skip); Executable::setting(key). Tests: C++ [options], Python
    test_model_file_runtime_options; unit / remote / save-load tests pass. The app gets them when the phase 3 export
    passes runtime_options (Kokoro has no tuned file)
- [x] I4.29 Prefill attention vs MLX steel (from I4.7: MLX 19 % / 12 % faster at T = 401 / 2048): flash2 forced at
  <= 2048 keys: attention -4 % at T = 2048, +14 % at 401, e2e in noise (rule unchanged); K stored transposed in
  threadgroup memory (MLX's layout, new `_t1` variants): attention +5-12 % at 2048, +4 % at 401 (scalar scatter stores)
  -> reverted (2026-11-13). Bound: an MLX-level kernel saves ~1.5 % of prefill 300 s, ~0.6 % at 30 s; next try only
  with `prof-lokinfer counters` on both kernels first (report section 4 item 1a)
  - Search online first: MLX steel_attention.h (BQ 32 / BK 16, transposed K, V before softmax), MFA
    AttentionKernel (D-blocked S, 128-key traversal, spilled O) - done by the I4.7 agent
- [x] I4.30 (built opt-in 2026-11-13, user: "try it behind a setting"): `f16.gemm_acc16` = steel f16 GEMM + SwiGLU GEMM
  `_a16` variants (AccumType half) on the default tiles; kernel test (f16-sum bound, checks the setting takes effect).
  Mac, alternating x2: prefill 30 s -13 / -8 %, 300 s -12 / -9.5 % (busy machine). Accuracy: 13 transcripts = golden,
  s300 argmax kept at all 16 positions, but encoder RMS 15-40x torch f16's, s300 logits 10-40x, 14 prefill + 10
  encoder checks fail the contract -> stays off; user decision 2026-11-13: keep it off by default, available as the opt-in setting. Not on the 12-bit direct / tensor paths
  Precision decision (user): f16 accumulators in the prefill GEMMs (MFA's default for all-f16 GEMMs):
  measured -14 % GEMM time on our shapes (up to ~-10 % prefill, inferred); numerically lossy like the 8-bit KV ->
  not done (user 2026-11-13: no lossy changes at this stage)
  - Search online first: MFA GEMMDescriptor registerPrecisionC, f16-accumulation accuracy studies for LLM prefill
- [x] I4.31 (2026-11-13: the kernel is fine: kcase profile 4.10 ms GPU per GEMM = in-model 4.15; the bench's 4.71 ms includes the read-back of its 8 x 16 MB outputs, the 5.65 ms was a contended run; it also times the f16 [K, N] ops, not the 12-bit path: documented in the bench docstring) bench_f16_fused_gpu.py --only gemm reports much slower GEMMs than the in-model profile (qkv M=2048 5.65 vs
  4.15 ms; enc fc1 6.26 vs 4.24): find out why before using it for GEMM A/Bs
  - Search online first: n/a (tooling; compare its kernel / tile choice and timing method with prof-lokinfer)
- [x] I4.7 (2026-11-13, docs/impl-notes/research-apple-kernel-libs.md: MFA + MLX on our shapes; our GEMMs at parity
  or faster at the same precision; MFA needed an IR-level workaround on macOS 27) Study metal-flash-attention and other Apple GPU kernel libraries (profile them on our shapes)
  - Search online first: philipturner/metal-flash-attention, metal-benchmarks, MLX kernels, MPSGraph internals posts

- [x] I3.9 (closed 2026-11-13 with I4.0e: Mac GPU keeps the 12-bit planes + transient unpack above 50 rows, no f16
  copy; iPhone CPU keeps `rows<=120:sme; *:sgemm`, now ahead of llama.cpp at 10 / 30 / 300 s) Discuss the llama.cpp lead on prefill with the user (Mac GPU: w12 unpack vs f16 weights; iPhone CPU: our
  Accelerate GEMMs vs ggml's NEON f16), then act on the agreed plan
  - Search online first: llama.cpp mul_mm.metal / mul_mv_ext and its ggml-cpu f16 NEON GEMMs, MLX steel small-M paths,
    issues comparing llama.cpp vs MLX prefill on Apple Silicon, Accelerate f16 GEMM behaviour (BNNS / AMX) reports
- [x] I3.10 (2026-11-13, user allowed read-only git: `git archive v0.0.1`; perf/tags/v0.0.1.json = the best lokinfer number per device / case from the tag's own perf/results.json, 7 models; Qwen3-ASR did not exist in 0.0.1 -> N.A by definition) Compute the lokinfer 0.0.1 snapshot (perf/tags/v0.0.1.json) for the dashboard's compare views (later: user)
  - Search online first: how other projects keep per-release benchmark baselines (MLX, llama.cpp perf CI, asv)
- [x] I3.8 (DONE 2026-11-14 14:05-14:50, all 30 Mac GPU opt cases with today's defaults: enc 2 / 30 / 300 / 1200 s 8.24 / 47.65 / 447.05 / 2155.5 ms, prefill 2 / 30 / 111 / 300 s 26.69 / 136.91 / 500.79 / 1528.75 ms, decode 2 / 300 / 1200 s 9.84 / 11.62 / 16.42 ms, e2e 5 / 30 / 111 / 300 s / 30 min 254.1 / 1006.5 / 5929 / 15247 / 114412 ms; e2e 1200 s 96.2 s, non-golden at token 763 as known since 2026-11-05) Re-record the Mac GPU Qwen dashboard rows on a quiet machine (night, display asleep, `caffeinate -i -s`):
  the 2026-11-11 daytime record (load 2.3-4.1, display + aerial wallpaper) overwrote the 2026-11-10 rows with slower
  values (decode 30 s 10.59 -> 12.7, e2e 30 s 1083 -> 1159, e2e 30 min 110.7 -> 137 s; enc unaffected). Re-recorded 2026-11-11
  ~11:05 with the Mac free (user)
  - Search online first: how others record stable Apple GPU benchmarks: MLX / llama.cpp benchmark methodology, Apple GPU clock / power-state behaviour (powermetrics), posts on noisy Metal timings
- [x] I3.7 Mac decode: the two standalone rmsnorm dispatches per layer (2026-11-11): bound −0.31..−0.57 ms (3-6 %,
  GPU busy, daytime noise +-0.2 ms); built `*_w12_ss` ops (the producing GEMV leaves the sum of squares; modes:
  last-arrival total / consumer-summed partials): no resolvable gain (the device fence + atomic cost what the dispatch
  saved; partials per simdgroup cost more) -> opt-in `f16.rms_ss`, graph ready for a quiet-machine A/B
  (docs/kernels/gemm.md "rmsnorm sums of squares")
- [x] I3.3 Mac decode qkv path (65 % SOL): per-op GEMV shape for the rmsnorm ops (f16.gemv_w12_rmsop): 4x2 stays
  (others +1.1 to +7.6 %); with the fused-rms and prefetch results, the qkv headroom is the separate rmsnorm's
  latency, not addressable by shape
- [x] I3.2 iPhone audio_cnn conv GEMMs: 64x96 tensor tile for N = 480 (no 512 round-up): enc 30 s −0.4 % (noise),
  opt-in (f16.tensor_96)
- [x] I3.1 iPhone encoder window attention on tensor ops (2026-11-10): enc 30 / 300 s −2.9 / −2.5 % (recorded 51.56 ->
  50.07, 487.1 -> 476.0 ms)
- [x] I2.17 iPhone 12-bit tensor-op GEMM (2026-11-10, lk_f16t_gemm*_w12_nax, up to 112 rows): prefill 2 s −35 %, 5 s
  −9 %; above 112 rows unpack + f16 GEMM stays (B re-unpacked per 64-row tile). Tried: 64 rows per simdgroup (+70 to
  +89 %, registers). Bounded, not built: staging the unpacked B tile in threadgroup memory only halves the per-weight
  unpacks (M / 64 instead of M / 32), not enough at T = 401 (+43 % to recover)
- [x] I2.14 iPhone A/Bs (2026-11-10): auto split default on iOS, im2col_v8 default on iOS, decode_last / gqa_pair off
- [x] I2.15 Encoder I/O (2026-11-10): im2col 16 B per thread (Mac −1.9 %, iPhone −2.2 %), layernorm row in registers
  (0.86 -> 0.47 ms), audio_cnn batch tuning (no gain), rmsnorm vector path reverted (breaks fused-vs-separate bit
  identity)
- [x] I2.16 Prefill attention: q-head pairs share K / V tiles (f16.attn_gqa_pair, opt-in): iPhone +0.5 / +2.7 %, Mac
  +1.3 / +1.4 %: off
- [x] Re-record the Mac GPU Qwen rows on AC power (done 2026-11-10 09:19, worklog)
- [x] I2.13 Decode attention split count (2026-11-10): auto = ceil(n / 128) splits up to 16, macOS default (C = 15600
  −5.3 %, C = 480 / 4096 −0.7 / −0.9 %); [ ] iPhone A/B (iOS keeps 256)
- [x] I2.12 Decode attention without the combine dispatch (last split merges): no gain on Mac or iPhone -> removed
  (2026-11-10, simplifies the partials-as-scratch conversion)
- [x] iPhone: Qwen GPU model tests + kernel tests on the partials-as-scratch graph (409 passed, 2026-11-10)
- [x] I2.4 (bounded 2026-11-10, not built: skipping qknorm_rope_kv entirely saves 0.06-0.2 ms per decode step, <= 1.5 %
  upper bound; the two dispatch removals that were built (no-combine attention, fused rmsnorm) gained 0 / lost) Decode: QKV GEMV + QK-norm / RoPE / KV write in one kernel (≈ 0.2 ms, −2 %; needs head-complete
  threadgroups: occupancy risk)
- [x] I2.5 "ncu mode" per-kernel GPU counters (tooling) (2026-11-09: `prof-lokinfer counters "<kernel case>"` = the
  `kcase:<case>` target (one op of bench_f16_fused_gpu.py's cases, x8 per call, looped) under Metal System Trace + GPU
  Counters: the trace-wide counters are that kernel's own; ~3 min per kernel (xctrace export). First reading: steel GEMM
  qkv M = 401: ALU limiter 93 % while busy, F32 utilization 85 %, F16 utilization 9 %, buffer read limiter 27 %,
  compute occupancy 36 %: the f16 GEMMs are compute-bound on the F32 pipe (float-accumulating simdgroup MMAs) — the
  practical ceiling for f16-in / f32-accumulate; only half accumulation (a semantics change vs the reference) would
  move it)
- [x] I2.6 Multi entry-point graphs (built 2026-11-09, user: "Build it now"): IR `exec @name`, .lkm v3, per-region
  passes / verifier, hoist-init per entry + init CSE (shared weight work runs once), runtime child executables sharing
  init results / constants / arenas, Python `lk.compile_multi` + `model.entry(name)`; tests: lit
  multi_entry_shared.lkir, tests/python/test_multi_entry.py (CPU + GPU + save / load). Gain for Qwen ~0 (weights
  already shared by reference, init does no work); docs compiler.md / python-api.md
  - [x] remote executors: ENTRY message (feature "entries", 2026-11-10; tested on serve + iPhone)
- [x] I2.7 Buffer padding / alignment requirements (measured 2026-11-10: misaligned K +3.5 to +8.7 % per steel f16 GEMM,
  misaligned N +1.3 %; no current GPU f16 model has such shapes: not built; pad K to 32 if a future model does)
- [x] I2.8 iPhone pass (P17; phone granted 2026-11-09 evening): deploy OK (Catch2 735,899 assertions), Qwen GPU model
  tests incl. gpu-w12 20 passed, new kernel tests (nk / w12 / attention / CNN incl. the tensor-op transposed SwiGLU)
  102 passed. In-model A/Bs (iPhone 18 Pro Max, nominal throughout; scratchpad phone/ab_phone.py, RUN2 device times):
  - commit growth 4 vs off, decode C = 480: 33.56 vs 33.58 ms (no effect on iOS) -> stays off
  - w12 vs [K, N] (alternating sessions): decode C = 480 26.69 vs 33.31 ms (−19.9 %); prefill 10 s 103.8 vs 66.6 ms
    (+56 %), 30 s 189.8 vs 151.0 (+26 %): the unpack costs ~38 ms per call on the 105 GB/s bus. LM weights 2.8 ->
    2.0 GB. DECIDED (best E2E, 2026-11-09 ~20:40): w12 is the GPU default; measured e2e kn -> w12: iPhone 5 s 781 ->
    653 ms (−17 %), 30 s 3030 -> 2438 (−20 %); Mac 5 s 291 -> 272 (−6.5 %), 30 s ~1255 -> ~1130 (−10 %)
  - [N, K] decode: 32.95–33.03 vs 33.31 ms (−1 %): not worth the prefill +2 %
  - attention head-dim split, prefill 300 s: 836 vs 821 ms (+1.8 %) -> stays off
  - [x] (fixed 2026-11-09 ~21:17: one mapping per file + one GPU wrap per constant memory per process, runtime.md
    "Memory"; Mac test via lokinfer-serve; iPhone: 3 Qwen decode copies = 2.79 GB GPU allocations total (was 10.84),
    all three run, identical logits) a GPU timeout ("MTL4CommandQueueErrorDomain 1") with 3 copies of the decode graph loaded in one session (also 3
    identical default graphs; each alone and any pair fine). Cause measured (MEMORY): every loaded model wraps its own
    MTLBuffers over the same weight blobs: gpu_allocated 0.51 -> 3.95 -> 7.40 -> 10.84 GB for 1 / 2 / 3 copies, beyond
    what the iPhone GPU keeps resident -> paging -> watchdog. Fix to build (Mac-testable with lokinfer-serve): share
    one mapping + GPU wrap per blob across the executor's models (production loads each model once: not urgent)
- [x] (2026-11-10: docs/impl-notes/phase2-gpu-forward-pass.md + phase2-fusion-and-io-audit.md; runtime / compiler /
  profiling / kernels docs updated as features landed) Docs: design notes per section (docs/impl-notes/phase2-*.md), runtime.md / compiler.md / profiling.md /
  qwen3-asr.md updated as features land

### Speech-to-text in lokinfer — Qwen3-ASR phase 3 (designed 2026-11-06; started 2026-11-14 night; status: impl-notes/phase3-plan.md)
Design + decisions: docs/impl-notes/speech-to-text-design.md; research: docs/impl-notes/research-speech-to-text.md.
**Ultimate goal (user): the full E2E binary faster than the PyTorch / MLX pipelines end to end (warm: model loaded,
call → text), with the same output as today's Python path (english-practice: transformers, English, greedy,
transcription_only).** Mac first, English only, Qwen3-ASR only with generic shared layers.
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14: lokinfer_speech, tests green Mac + iPhone; docs/impl-notes/phase3-plan.md F1) Shared audio layer: WAV reader (FLLR / EXTENSIBLE / 8-16-24-32-bit / float), mean downmix, Kaiser-sinc polyphase
  resampler (kaiser_best constants; tests vs torchaudio ~1e-6), parameterized log-mel (≤ 1e-5 vs the HF extractor),
  quiet-point splitter (= reference.split_long)
  - Search online first: WAV parsing edge cases (libsndfile / dr_wav / miniaudio source), resampler design (libsamplerate, soxr, Kaiser-sinc polyphase references), what whisper.cpp / qwen-asr / mlx-audio do for input audio
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14 except the generation loop (-> F3 / F4); phase3-plan.md F2) Shared text layer: byte-level BPE tokenizer in C++ (binary converted from tokenizer.json; NFC; Qwen2
  pre-tokenizer; tests + fuzz vs the Rust `tokenizers`), streaming detokenizer, generation loop (chunked prefill,
  session-owned KV cache, eos / max / capacity / cancel stops)
  - Search online first: byte-level BPE in C++: tokenizers-cpp, llama.cpp's llm_tokenizer_bpe (Qwen2 pre-tokenizer regex), sentencepiece / tiktoken C ports, NFC handling, test suites other ports use
- [x] (BUILT 2026-11-15 as P5, OPT-IN LOKINFER_STT_PIPELINE=1: argmax_f32_gpu + decode.gpu graph + runAsync; see the perf plan below) Device-side argmax in the decode graph (4 bytes read back per token); token id fed back on the device;
  pipelined decode (step N+1 enqueued before reading token N), then K steps per commit with the ICB replay
  - Search online first: device-side sampling / argmax: llama.cpp's Metal argmax + graph reuse, MLX generate loops (async eval), CUDA graphs for decode in vLLM / TensorRT-LLM, posts on removing per-token host round trips
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14 as src/speech/speech_to_text.cpp + models/qwen3_asr/export.py; phase3-plan.md F3) models/qwen3_asr: `SpeechToText::load` / `transcribe(pcm, frames, rate, channels, options)` (prompt ids,
  N_a, chunk layout, chunked prefill, `max_new_tokens = 128 + 8·s`, transcription_only parsing, capacity-based split);
  a features-in path for golden tests; Python mirror
  - Search online first: speech-to-text APIs: whisper.cpp's C API, mlx-audio / qwen-asr / faster-whisper interfaces (options, streaming, long audio splitting), Qwen3-ASR's official inference code and chat template
- [ ] (DEFERRED 2026-11-14 night, mine: <= 56 MB of ~3.6 GB, needs model.py build_* restructured into one compile_multi; phase3-plan.md F6) Phase 3: compile the encoder and generate graphs as one multi-entry executable (shared arena: <= ~56 MB saved, I4.32)
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14 as LoadOptions::warmup) Phase 3: SpeechToText load makes one throwaway call per graph on macOS (decode on a C = 1 KV cache: 48-53 ms
  at load; the first real call 66-70 -> 12 ms; I4.39: driver wiring on first use, not moved by any residency trick).
  Not on iOS: no such cost there, the warm-up made the first real call 34 -> 41 ms (I4.40)
  - Search online first: ebiten issue 3866 (first use after idle: driver-internal wiring), kapitsa PR 206 / ollama
    issue 18744 (macOS 27 unwiring), llama.cpp / MLX warm-up runs (llama-bench warmup, mlx_lm generate warmup)
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14 as src/speech/model_store.cpp + download.mm; phase3-plan.md F7) Model cache: `--model <name>` downloads the pinned HF snapshot and converts it once (C++: HTTP download,
  safetensors reader, weight folding, tokenizer binary) into `~/.cache/lokinfer/models/<name>`
  - Search online first: model caches: Hugging Face hub cache layout and its C / C++ clients, llama.cpp's -hf download flow, whisper.cpp model download scripts, checksum / resume handling
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14 as tools/speech_to_text.cpp; phase3-plan.md F5) `utils/speech-to-text` binary: `--input FILE|-`, `--raw-f32 --rate --channels`, `--model`, `--device`,
  `--max-pass-seconds`, `--max-new-tokens`, `--format txt|json`, `--timings`
  - Search online first: speech-to-text CLIs: whisper.cpp main / whisper-cli options, faster-whisper CLI, mlx-audio CLI (input formats, output formats, device flags)
- [x] (COMPLETE 2026-11-15, step 7; IMPLEMENTED 2026-11-14; phase3-plan.md F8: golden clips via the API exact, one pass vs split WER measured) Correctness: generated ids = transformers greedy `generate` on the golden clips (near-tie rule), text =
  `decode(transcription_only)`; > 20 min in one pass vs split (accuracy check)
  - Search online first: ASR correctness: Qwen3-ASR's official eval (transformers generate settings), WER tooling (jiwer), how whisper.cpp / mlx-audio validate against reference outputs, greedy near-tie handling
- [x] (COMPLETE 2026-11-15, step 7; FIRST ROUND 2026-11-14: lokinfer ahead of transformers MPS 1.30-1.88x and mlx-audio 1.05-1.52x in every case; other baselines pending; phase3-plan.md F9) E2E benchmark (warm; 2 s … 30 min + 48 kHz stereo) vs qwen-asr / transformers MPS + CPU, mlx-audio Python +
  Swift, llama.cpp mtmd; on the dashboard; lokinfer must win
  - Search online first: E2E ASR benchmarks: whisper.cpp / mlx-audio / faster-whisper benchmark methodology, Open ASR Leaderboard RTF measurement, long-audio chunking benchmarks
- [x] (DONE 2026-11-15: PASS, Mac + iPhone identical to Python on 55 / 55; user approved the reading) Qwen-ASR STT E2E correctness test (user's spec): tests/e2e/qwen_asr/, docs/qwen-asr-e2e-test.md
- Phase 3 perf plan (docs/impl-notes/phase3-perf-ideas.md, 2026-11-15 audit; user: do it after the tests and the user's check; no speculation):
  - [x] P1 (DONE 2026-11-15: Mac load 551 -> 214 ms, -61 %; footprint same; default tier green; iPhone not measured yet: phone away) map weight blobs MAP_SHARED
    - Search online first: geistlib issue 541, llama.cpp src/llama-mmap.cpp, Apple MTLResidencySet docs (private vs shared mappings)
  - [x] P2 (DONE 2026-11-15: LOKINFER_STT_LOAD_TIMES=1 stage timers; warm fresh-process load 223 ms = tokenizer 16 + encoder 64 + generate 45 + decode 10 + warm-up 80; first load after a new build 1.38 s = Metal shader compile, once per build -> binary archive idea) attribute the fresh-process load
    - Search online first: MLX mlx/io/load.cpp parallel pread, llama.cpp PR 18012, F_RDADVISE usage, WhisperKit / Core AI load paths
  - [x] P3 (CLOSED 2026-11-15: no cliff; the audit number was the GPU clock after a long decode, diary qwen3-asr-f16-mac-gpu.md) encoder 30 s -> 60 s cliff
    - Search online first: Qwen3-ASR encoder windowed attention (qwen_asr / transformers modeling), MLX / llama.cpp Whisper-style encoder kernels at long N
  - [x] P4 (CLOSED 2026-11-15: no exact cheap fix (clock ramp after idle; a prepare() can't hold the clock through speech); EXPLAINED 2026-11-15 with powermetrics: the GPU power budget steps the clock down to ~1040-1200 MHz after a few s of sustained load -> encoder / prefill up to 1.5x slower, decode unaffected; idle ramp ~15 ms at call start; 21 ms first decode step = 0.07 %, dropped) no GPU idle between stages + bounded pre-warm
    - Search online first: Asahi drm/asahi hw/mod.rs power tables, macmon, WWDC21 10157 / WWDC25 226 GPU performance state, Anukari Apple GPU clock posts
  - [x] P5 (BUILT 2026-11-15, OPT-IN LOKINFER_STT_PIPELINE=1: same tokens; Mac decode -1..-3 %/step but the power budget is spent sooner; iPhone on-device (GREEDY_TOK depth 1 vs 0): only -0.2..-0.7 % more: the per-step gap is already hidden; stays opt-in) pipelined greedy decode (GPU argmax, token stays on the GPU)
    - Search online first: MLX transforms.cpp / eval.cpp (MAX_ACTIVE_TASKS), Metal 4 MTL4CommandQueue commit:count: / indirect dispatch, mlx-lm generate_step, arXiv 2605.30571, arXiv 2608.08730
  - [x] P6 (CLOSED 2026-11-15: iPhone bound with the combine kernels skipped (timing only): 33.55 -> 33.42 ms per step at s30, 34.74 -> 34.21 at s111 = <= 0.4-1.5 %; Mac bounded <= 3 % in phase 2 (I4.55)) fold combine + o-projection into decode attention
    - Search online first: FlashDecoding++ / flash-decoding combine fusion, llama.cpp Metal flash-attn-ext vec + o-proj, MLX sdpa_vector 2-pass
  - [ ] P7 (PARKED 2026-11-15: only audio > ~5 min iPhone / > 20 min Mac is split; the app doesn't record that long) lockstep batched decode of split passes (identity-preserving wide GEMV, B = 2..7)
    - Search online first: mlx-audio PR 783, transcribe.cpp run_batched_step_loop, MLX issues 4265 / 4819, mlx-lm PR 443
  - [x] P8 (CLOSED 2026-11-15: english-practice never sends a context prompt (no prompt= in the web code), so nothing to reuse) prefix KV reuse with a context prompt
    - Search online first: llama.cpp prompt cache / --cache-reuse, antirez qwen-asr LCP prefill reuse, mlx-lm prompt_cache
  - [ ] P10 (PARKED 2026-11-15: prefill pruning + quiet CPU already in; powermetrics now usable for clock checks; left = tooling only: iPhone sustained bench, signposts) iPhone sustained bench; signposts
    - Search online first: antirez qwen-asr last-layer pruning, NeurIPS 2026 M4 contention study, WhisperKit sustained benchmarks, arXiv 2603.23640, macmon
  - [x] P11 (BUILT 2026-11-15, default on Mac + iPhone: same tokens (tests, golden, STT E2E 55/55 both devices); iPhone head 5.90 -> 2.63 ms per step (~-10 % decode); Mac neutral under sustained load (ALU-bound unpack at the lowered clock); +~250 MB) certified-exact LM head
  - [x] P11b (TRIED 2026-11-15, dropped: 8-bit screen 1.68 / 1.78 ms fresh / sustained vs dense 1.83 / 1.74 and 6-bit 1.24 / 1.33: more bytes, int8 -> float costs like the unpack; code removed) Mac: 8-bit (char4) screen
  - [x] Metal binary archive for the first load (CLOSED 2026-11-15, analysis: the first load after a build / install pays ~1.1 s of shader compile once; the macOS / iOS system shader cache keeps it warm afterwards (64 ms), a runtime-filled archive is invalidated by a rebuild exactly like that cache, so only a prebuilt per-GPU-family archive shipped with the app would help: ~1 s once per app update, not worth the offline harvesting)
    - Search online first: certhead (github nickharris808/certhead) bytes-vs-time notes, MLX qmv int8 kernels (quantized.metal), llama.cpp Metal q8_0 mul_mv kernel
    - Search online first: certified top-k / screening LM heads (certhead), MIPS screening with error bounds, llama.cpp / MLX LM-head costs
- Later: speed modes on top of the configurable options (deliberate splitting with parallel / batched passes,
  decoding beyond greedy, e.g. speculative), benchmarked as their own category, not against the reference-matched rows
- Later: iPhone binding, english-practice switch, timestamps, VAD, other languages, cold start

### Q8 — Docs
- [x] (2026-11-07: all listed gaps closed — perf-dashboard.md, baselines.md, iphone-baselines.md, status header,
  per-kernel profiles, the "Memory" section) `docs/models/qwen3-asr.md` (contract, gate results, correctness, memory, gap, bf16 side measurement),
  `docs/correctness-testing.md` (f16 calibrated-bound rule), `docs/perf-dashboard.md`, `docs/baselines.md`,
  `docs/runtime.md` if touched, `README.md` (models list) (2026-11-06: README, correctness-testing.md, baselines.md § 8,
  qwen3-asr.md mostly done; missing: perf-dashboard.md never mentions Qwen3-ASR; baselines.md table row 27 still says
  "not on the dashboard yet"; qwen3-asr.md status header says iPhone model tests / baselines / timings pending, no
  per-kernel profile or 300 s memory numbers; iphone-baselines.md llama.cpp section still says "no iPhone timing yet")

## Llama 3 f16 port (user, 2026-11-15; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Models: Mac `meta-llama/Llama-3.1-8B-Instruct`, iPhone `meta-llama/Llama-3.2-1B-Instruct` (f16; weights ship bf16).
Forward pass only (no tokenizer / sampling / chat pipeline). Plan + status: `impl-notes/llama3-f16-port-plan.md`.

- [x] L0 (2026-11-15) Todo list (this section + the dashboard TODO) and the plan doc
- [x] L1 (2026-11-15: configs + reference semantics in the plan doc; needs a RoPE op from a precomputed f32 inv_freq table, head_dim 64 attention, GQA 4:1, untied head) Study the model (Llama 3.1 / 3.2 architecture: GQA, RoPE llama3 scaling, SwiGLU, tied vs untied head)
  - Search online first: HF transformers modeling_llama.py (LlamaRotaryEmbedding rope_type "llama3"), Meta llama-models reference model.py, the 3.1 / 3.2 model cards (config: layers, heads, head_dim, rope_theta, rope_scaling)
- [x] L2 (2026-11-15: reference greedy loop = transformers generate, 1B 80 / 80 and 8B 60 / 60 tokens, f16 MPS) Reference model: transformers LlamaForCausalLM at the pinned revisions, the exact settings we port (f16 weights, eager attention), run on the Mac (8B and 1B)
  - Search online first: transformers Llama fp16 known issues (overflow, attention implementation), the pinned commit of each repo
- [x] L3 (2026-11-15: impl-notes/llama3-f16-port-plan.md 'L3': reused Qwen's LM kernels; new: no QK-norm, llama3 RoPE table, head_dim 64, untied 128k head) Study for the port: what lokinfer already has (Qwen3-ASR LM kernels: GEMM / GEMV, decode / prefill attention, rmsnorm, rope, SwiGLU), what is new (head_dim 64 for 1B, llama3 RoPE frequencies, untied 128k-vocab head, no QK-norm, no biases), risks
  - Search online first: llama.cpp llama arch (llm_build_llama), MLX mlx-lm models/llama.py, how they handle llama3 rope scaling and head_dim 64
- [x] L4 (2026-11-15: 8B Mac prefill 16 / 128 / 512 / 2048, decode C 128 / 1024 / 4096 / 16384; 1B iPhone prefill 16 / 128 / 512 / 2048, decode C 128 / 1024 / 4096 / 8192; GPU only for now (mine)) Important shapes: prefill lengths and decode contexts per device (8B Mac / 1B iPhone; real chat use)
  - Search online first: llama-bench default cases (pp512 / tg128), MLX-lm benchmarks, typical on-device chat context lengths
- [x] L5 (2026-11-15: 1B 4 cases 3.2 min, 8B 4 cases ~15 min; f16 tokens vs f64 argmax differ only at near-ties (gaps 0.007 / 0.0025)) Golden data: decide precision + correctness rule (f16 calibrated bounds + near-tie rule, docs/correctness-testing.md), then float64 truth (streamed upcast) + torch f16 outputs + top-2 gaps on the shapes
  - Search online first: Qwen3-ASR golden setup (models/qwen3_asr/reference.py), big-models.md memory rules for an 8B f64 reference
- [x] L6 (2026-11-17 09:54: Core AI iPhone re-time done (L6a); 2026-11-16 reopened (user: the fastest frameworks are the baselines; Core AI, the expected fastest, was skipped): 2026-11-15: llama.cpp / MLX / torch MPS recorded; lokinfer iPhone 1B recorded (decode C=128 22.7 ms, prefill 2048 424 ms); iPhone llama.cpp recorded (new text-LLM harness lokinfer-baselines/llamacpp-ios --llama-llm, verify = golden tokens): lokinfer ahead on prefill -17..-35 %, decode a tie (-2..+0.4 %); MLX Swift on the iPhone recorded (new harness lokinfer-baselines/llama3-mlx-swift, verify = golden tokens): lokinfer ahead on all 8; the 1B on the Mac not needed (not a dashboard device)) Baselines on the shapes: llama.cpp (F16, Metal), MLX (mlx-lm f16), torch MPS f16, iPhone: llama.cpp + mlx-swift (1B); on results.html
  - Search online first: llama.cpp convert_hf_to_gguf --outtype f16, llama-bench, mlx-lm generate / benchmark, mlx-swift-examples LLMEval
  - [x] L6a (2026-11-16: recorded, lokinfer ahead on every case; Mac 8B: prefill 16 / 128 / 2048, decode C=128 / 1024 clean (decode 4096 / 16384, prefill 512 page on a 32 GB Mac: the 8B specialization is 31 GB; their best calls are still slower than lokinfer); iPhone 1B all 8 cases; 2026-11-17 09:54 iPhone re-time with the one-call prefill DONE + recorded (verify match): prefill 16 / 128 / 512 / 2048 = 26.15 / 33.46 / 110.70 / 449.16 ms (was 55.9 / 61.9 / 143.1 / 488.0), decode C=128 26.36 (unchanged) -> vs lokinfer 23.33 / 38.89 / 109.22 / 423.92: Core AI now AHEAD at prefill 128 (-14 %), prefill 512 within 1.4 % (re-measure) -> L15 reopened; earlier: the first attempt lost the phone connection right after load (CoreDevice 'connection invalidated'; the phone was on battery) -> the phone is unreachable ('available (paired)', not connected: unplugged / locked); waiting for it (checked every 5 min; still unreachable at 23:35), then retrying) Core AI (coreai-models f16 export): Mac 8B + iPhone 1B
- [x] L7 (2026-11-15: models/llama3/model.py basic graph + fold; new op rope_tab (CPU + GPU, tests); 1B basic on the Mac GPU = the golden tokens on 4 / 4 cases) Basic implementation (models/llama3: basic f16 graph, ops one by one, op tests incl. head_dim 64)
  - Search online first: lokinfer models/qwen3_asr/model.py build_generate basic path, docs/impl-notes/qwen3-asr-f16-kernels.md op contract
- [x] L8 (2026-11-15; near-tie token rule: Mac GPU 1B basic 4 / 4, 1B opt 4 / 4, 8B opt 4 / 4 (tests/models/test_llama3.py); iPhone GPU 1B opt: short identical, medium = the f64 near-tie at token 8 (bench/models/bench_llama3_iphone.py); logit bounds at 80 golden rows per case vs f64 (<= 4x torch f16's RMS error; worst 2.1x 1B opt, 1.5x 8B), tests/models/test_llama3.py *_logit_bounds) E2E model test vs the goldens (Mac 8B, iPhone 1B; optimized-variant-only rule for big models)
  - Search online first: tests/models/test_qwen3_asr.py structure, docs/correctness-testing.md f16 rules
- [x] L9 (2026-11-15: Qwen's optimized LM without QK-norm: rmsnorm+QKV GEMM, rope_kv_opt (new), attention_gqa_opt, o GEMM + residual, rmsnorm+gate|up GEMM + SwiGLU, down GEMM + residual, last-layer tail pruning, [N, K] weights) Fusion plan (decide the fused kernels: reuse Qwen's opt kernels where they fit)
  - Search online first: llama.cpp Metal kernel list for llama decode, MLX fused ops (rms_norm, rope, sdpa_vector)
- [x] L10 (2026-11-15: rope_kv_opt_f16_gpu, bit-identical to rope_tab + kv_write (6 cases, hd 64 / 128); opt graph passes the goldens: 1B 4 / 4, 8B 4 / 4) Fused kernels implemented + tested; E2E test still green
  - Search online first: the Qwen opt kernels (f16_fused.metal) and their tests
- [x] L11 (2026-11-16 done: worst kernel fixed = the few-row GEMM (prefill 16 69 -> 44 ms); 2026-11-15: prof-lokinfer targets llama3_{8b,1b}_{prefill,decode}; 8B prefill 2048: GEMMs 94 % of the time at 7.7-7.9 TF/s (peak ~10), attention 6 % at 50 % SOL; decode at ~405 GB/s = bandwidth) First kernel optimization pass (profile, fix the worst)
  - Search online first: docs/model-inference-optimization-guide.txt, prof-lokinfer on the new model
- [x] L12 (2026-11-15; 8B Mac: runtime_options.json from Qwen's + gpu.early_commit 0 + work budget 1000 GFLOP: decode 41 ms, ahead on 7 / 8 cases; the .lkm 'stored options not applied' / 'mmapped slower' findings re-tested: not reproduced, swap artifacts (options applied, .lkm decode 42.5 ms)) First model optimization pass (E2E profile, runtime options, autotune per device)
  - Search online first: docs/autotuning.md, docs/benchmarking.md iteration protocol
- [x] L13 (2026-11-16: every DEFAULT_META case recorded for lokinfer, llama.cpp, MLX / MLX Swift, Core AI, torch MPS (Core AI Mac: 3 paging cases not recordable, baselines.md § 9); main page: Llama 8B Mac + 1B iPhone, 8 rows each, all 'best') Benchmarks on the dashboard (results.html all shapes; main page <= 15 per device class)
  - Search online first: bench/perfdb.py DEFAULT_META, bench/models/bench_qwen3asr.py
- [x] L14 (2026-11-17 12:59: done with L15 (ahead on all 16 cases); 2026-11-16: prefill 512 settled: with 30 s idle before each case, 3 interleaved rounds, lokinfer 777.9 / MLX 857.3 / llama.cpp 929.0 ms (recorded); the earlier 'behind' was the bench window's thermal start state (powermetrics: lokinfer faster and ~16 % less energy per call sustained); decode ne4 / split sizes noise; 8B prefill 16 69 -> 44.4 ms with the new few-row MMA GEMM lk_f16o_gemm_fr (llama.cpp PR #29869 structure; llama.cpp 53.8); iPhone 1B prefill 16 24.0 -> 23.3; certified head: iPhone decode -12 % (C=128 19.9 vs llama.cpp 23.1), Mac neutral; next: prefill 512 / 2048 GEMM tiles (7.8 of ~10 TF/s)) Kernel optimization to the best (user, 2026-11-15: "implement the hell out of this model and beat the fastest reference frameworks")
  - Search online first: per kernel: llama.cpp Metal kernels (mul_mv_f16, flash_attn_ext), MLX (sdpa_vector, qmv / gemv), metal-flash-attention
- [x] L15 (2026-11-17 10:50: DONE: merged into the main tree (patch: f16_tensor.metal thin kernel templated on its block, f16.gemm_thin_tile rule, runtime_options.json iphone-gpu "*:32x32_ks1", test_f16_nk_gpu.py variants, diary llama3-f16-iphone-gpu.md); recorded iPhone 1B: prefill 16 / 128 / 512 / 2048 = 23.33 / 32.44 / 109.69 / 425.04, decode 19.90 / 20.30 / 21.55 / 23.48 ms -> ahead of Core AI (26.15 / 33.46 / 110.70 / 449.16, decode 26.36) and every other baseline on all 16 cases (512 by 0.9 %: compute peak for both, 5 levers tried); Mac kernel tests 2079 passed; LokiHost redeploy from main running; 10:33: iPhone 1B prefill 128 fixed in-model (agent, worktree ~/i/lokinfer-l15, to merge): thin tensor GEMM without K split, new f16.gemm_thin_tile = "*:32x32_ks1" on iphone-gpu: tune 39.37 (ks4) -> 34.24 (ks2) -> 32.83 ms (ks1) vs Core AI 33.46; 672 nk kernel tests passed on the phone, verify short / medium OK; prefill 512 a tie at the compute peak (5 levers tried, nothing kept); next: cooled 8-case bench + --record, then merge; 09:55: the risk materialized: Core AI iPhone 1B prefill 128 = 33.46 vs lokinfer 38.89 ms, prefill 512 110.70 vs 109.22 (thin); next: re-measure lokinfer 128 / 512 (30 s cool-down), then profile + optimize the 1B prefill at 128 rows on the iPhone; 2026-11-16: ahead of llama.cpp / MLX / MLX Swift / Core AI / torch MPS on all 16 dashboard cases; open risk: the iPhone Core AI prefill re-time (L6a) removes ~26 ms per prefill and could put Core AI ahead at prefill 128 (est. ~36 vs our 38.9 ms) -> then optimize that case) Model optimization until lokinfer beats the fastest baseline on every case, both devices
  - Search online first: docs/impl-notes/beating-llama-cpp.md, beating-apple-gpu-stack.md, the optimization diaries
- [x] L16 (2026-11-17 12:59: DONE: plan doc closed (L6 Core AI re-time, L14-L15 final numbers), docs/models/llama3.md iPhone table updated (Core AI re-time, prefill 128 32.4, decode with full GQA); 2026-11-16: docs/models/llama3.md written, README entry, baselines.md § 9, kernels/gemm.md + attention.md + runtime.md (few-row GEMM, RoPE ops), big-models.md (weights twice, disk), benchmarking.md (30 s protocol); time-accounting.md entry for the port (done 00:05), how-to-port-model-details.md step 0 got the forgetmenot rule; home-path scan of the public repo: fixed how-to-port-model-details.md, bench_llama3_baselines.py (now localconfig baselines_dir), phase3-plan.md (that line is also in commit c54f4ef); read-through of how-to-port-model-details.md done 00:33 (added: profiler-gap artifact + overhead / powermetrics method in step 12, re-measure before treating a case as lost in step 15); left: close the plan doc once L6a / L15's iPhone re-time is in (the iPhone unavailable: user 2026-11-17 09:08 "no iphone", /tmp/lokinfer-phone-disabled; deferred until the phone is back)) Final doc sweep + docs/models/llama3.md

## Llama 3 8-bit port (user, 2026-11-15 goal; started 2026-11-17 09:10, "keep going"; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Models (user's choice, MLX affine int8, group 64): Mac `mlx-community/Meta-Llama-3.1-8B-Instruct-8bit`, iPhone
`mlx-community/Llama-3.2-3B-Instruct-8bit`. Forward pass only. **Goal (user): "optimize the hell out of this model
and beat the fastest reference frameworks"**: steps 14-15 (B14 / B15) are required, on both devices. iPhone unavailable now (user, 2026-11-17 09:08: "no
iphone", /tmp/lokinfer-phone-disabled): Mac first, iPhone items deferred. Plan + status:
`impl-notes/llama3-q8-port-plan.md`.

- [ ] Open (2026-11-17 14:31): an 8-bit opt graph built while the 8-bit BASIC graph (models/llama3 build_generate(..., "basic") on load_weights_q8) is alive returns all-zero logits; the opt graph alone, two opt graphs of two loads, and every opt op run alone next to the basic graph are correct; freeing the basic graph first fixes it (tests/models/test_llama3.py: basic fixture class-scoped). Not GPU memory (17 GB of 26.8 GB working set; a null-buffer check added in executable.cpp never fired). Repro: scripts/repro/llama3_q8_basic_then_opt.py basic_then_opt norun. Next: instrument the full opt graph (per-op outputs) with the basic graph alive. 2026-11-18 21:05: narrowed: NOT reproduced at 3B 8-bit (3.4 GB per load) nor at 8B 4-bit (the same buffer count as 8B 8-bit, half the bytes): it depends on the total bytes (~17 GB with both 8B 8-bit graphs), not the buffer count; consistent with allocations silently not resident past a byte limit (Apple GPUs read zeros from non-resident memory), unconfirmed. Metal shader validation (MTL_DEBUG_LAYER + MTL_SHADER_VALIDATION) on the 8B case was stopped after 9.5 min: it roughly doubles memory (swap 16.8 / 17.4 GB on the 32 GB Mac); do not rerun it here. Only two 8B 8-bit graphs in one process hit it (the test fixture already frees the basic graph first): low priority
  - Search online first: Metal residency-set / MTLBuffer aliasing issues with many no-copy wrapped mmapped buffers (Apple developer forums, MLX / llama.cpp issues on wrapped mmap buffers)
- [x] B0 (2026-11-17 09:10: this section, the dashboard item, impl-notes/llama3-q8-port-plan.md) Todo list (this section + the dashboard TODO) and the plan doc
- [x] B1 (2026-11-17 09:14: w = scale * q + bias, q uint8 natural order in the U32 words, f16 scales / biases per 64; embedding + 8B lm_head quantized, 3B head tied; MLX / llama.cpp kernel structures and dispatch noted; Core AI has no int8 weight preset -> not a baseline here; plan doc B1) Study the format: MLX affine quantization (packed uint32 weights, f16 / bf16 scales + biases per 64-weight group, which layers are quantized, the embedding / head handling), the two checkpoints' configs
  - Search online first: mlx `mlx/backend/metal/kernels/quantized.h` (affine_qmv / qmm), mlx-lm `utils.py` quantize / `models/llama.py`, the two HF repos' config.json "quantization" blocks
- [x] B2 (2026-11-17 09:20: models/llama3/reference_q8.py: quantized storage, dequant on the fly in the compute dtype (f64 CPU / f16 MPS), shared R.forward / R.greedy; dequant = mx.dequantize bit for bit after f16 rounding on 600 M weights; torch q8 f16 greedy = mlx-lm's tokens (8b_short, 35 / 35 compared); mlx-lm vs the f16 model: same 13 tokens then its own path) Reference model: mlx-lm with these exact checkpoints (the format's own implementation), greedy loop = mlx-lm generate; plus a float64 path on the dequantized weights for goldens
  - Search online first: mlx-lm generate / `mx.dequantize` semantics, MLX issues on affine int8 accuracy
- [x] B3 (2026-11-17 09:21: plan doc B3: reuse the f16 graph + the w12 op family layout as *_q8_opt ops; decode = K-split int8 GEMV with sum(x) per group shared by all rows; 2-16 rows = few-row MMA with exact byte -> half; prefill = unpack-to-f16 + steel first, a dequantizing loader if it shows) Study for the port: what the f16 Llama port gives (graph, attention, RoPE, few-row / GEMV structure) vs what is new (int8 GEMV / GEMM with per-group scale + bias, quantized embedding / LM head, 3B config on the iPhone), risks
  - Search online first: llama.cpp Q8_0 Metal kernels (kernel_mul_mv_q8_0, mul_mm q8_0), MLX qmv_fast / qmm_t, lokinfer's w12 GEMV / GEMM (docs/kernels/gemm.md)
- [x] B4 (2026-11-17 09:21: bench/perfdb.py DEFAULT_META "Llama-3.1-8B-Instruct-8bit" (the f16 8B's cases, comparable) and "Llama-3.2-3B-Instruct-8bit" (decode to C=8192)) Important shapes: 8B Mac (same cases as f16), 3B iPhone (prefill 16 / 128 / 512 / 2048, decode C up to 8192)
  - Search online first: llama-bench / MLX quantized benchmark cases; the f16 DEFAULT_META
- [x] B5 (2026-11-17 09:38: goldens.py --format q8, 15 min: 4 cases (prompts 46 / 515 / 2089 / 4233), torch f16 on the f16-rounded dequant + float64 on the exact (G-true) and f16-rounded (G-f16w) dequantized weights -> q8_8b_<case>.npz; torch f16 tokens = the f64 argmax at every position, min top-2 gap 0.012) Golden data: correctness rule for quantized weights (reference = the dequantized model: float64 on dequantized weights, plus mlx-lm's own tokens), near-tie rule
  - Search online first: docs/correctness-testing.md, models/llama3/goldens.py
- [x] B6 (2026-11-17 12:59: DONE: Mac (llama.cpp Q8_0 + MLX) and iPhone (llama.cpp Q8_0 + MLX Swift) recorded; MLX Swift decode C=8192 on the 3B dies on the phone (memory; alone too) -> unsupported; 11:58: iPhone 3B MLX Swift recorded (verify match): prefill 93.21 / 125.48 / 387.42 / 1508.00, decode C=128 / 1024 / 4096 = 32.80 / 33.57 / 36.85 ms; decode C=8192: the app died (memory, no exit line) -> retry alone queued; fastest iPhone baseline per case so far: prefill 16 / 128 llama.cpp (56.7 / 122.1), 512 / 2048 MLX Swift (387.4 / 1508.0), decode llama.cpp (32.5 / 33.3 / 36.6 / 40.8); lokinfer's own iPhone 3B run queued; 11:52: iPhone 3B llama.cpp Q8_0 recorded (verify match): prefill 16 / 128 / 512 / 2048 = 56.74 / 122.08 / 433.36 / 1852.41, decode C=128 / 1024 / 4096 / 8192 = 32.48 / 33.33 / 36.59 / 40.81 ms; MLX Swift running; 11:46: 3B Q8_0 GGUF converted (3.4 GB); 3B q8 goldens done (12 min; torch f16 tokens = the f64 argmax at every position, min gap 0.038); iPhone harnesses take LLAMA3_DATA (verify data dir; MLX Swift + llama.cpp apps rebuilt); iPhone 3B baselines running (llama.cpp Q8_0, then MLX Swift; one model on the phone at a time; ~20 min); 11:31: iPhone 3B started: mlx-community 3B 8-bit checkpoint present (3.4 GB), meta-llama/Llama-3.2-3B-Instruct downloaded (rev 0cb88a4, tokenizer + Q8_0 GGUF source); benches generalized (bench_llama3_baselines.py / bench_llama3_iphone.py --size 3b-q8, goldens XLONG 3b); Q8_0 GGUF conversion + 3B q8 goldens queued behind the Mac decode re-measure; next: MLX Swift + llama.cpp iPhone runs on 3B; 09:50: Mac recorded (--record): llama.cpp Q8_0 prefill 16 / 128 / 512 / 2048 = 52.6 / 241.1 / 1003.1 / 4533.8 ms, decode C=128 / 1024 / 4096 / 16384 = 33.5 / 39.3 / 43.2 / 50.3 ms; MLX prefill 81.1 / 254.1 / 1099.0 / 4528.3, decode 23.8 / 25.0 / 26.0 / 32.3 ms -> the fastest per case: prefill 16-512 llama.cpp, prefill 2048 + all decode MLX (MLX decode 23.8 ms = ~336 GB/s); left: iPhone 3B MLX Swift + llama.cpp (phone back 09:49); 09:39: llama.cpp Q8_0 GGUF conversion from the bf16 checkpoint running; 09:40: bench_llama3_baselines.py --size 8b-q8 (MLX on the mlx-community checkpoint, verify = the q8 golden tokens; llama.cpp on the Q8_0 GGUF, check = the f16 reference's first 8 words since Q8_0 is another quantization)) Baselines (top candidates only): Mac MLX (these exact checkpoints), llama.cpp (Q8_0 GGUF: same 8.5 bits / weight, symmetric blocks of 32: a fair equivalent); Core AI not supported (no int8 weight preset in coreai-models, B1); iPhone MLX Swift, llama.cpp (deferred: no iPhone)
  - Search online first: llama.cpp convert to Q8_0, coreai-models compression options (int8 per-block), mlx-swift-lm quantized loading
- [x] B7 (2026-11-17 09:39 done: the basic 8B 8-bit graph passes B8's tests; 09:24: dequant_q8 op CPU + GPU (one f32 fma, rounded to f16), transpose flag for the basic gemm's [K, N] layout; tests/kernels/test_dequant_q8.py 21 passed (vs exact f64 -> f16, edge values, both layouts); 09:28: models/llama3/model.py sizes "8b-q8" / "3b-q8" (3B config: 28 layers, d 3072, 24 / 8 heads, hd 128, ffn 8192, tied; checkpoint ff05489 downloaded, 3.2 GB), load_weights_q8 (mmapped from the safetensors, no fold), the basic graph through dequant_q8; its first run waits for the goldens job (one big model at a time)) Basic implementation: dequantize op (CPU + GPU) + the f16 graph on dequantized weights, then int8 GEMV / GEMM ops; op tests
  - Search online first: MLX affine dequantize reference, lokinfer w12 unpack ops
- [x] B8 (2026-11-17 09:39: tests/models/test_llama3.py test_8b_q8_basic_{greedy,logit_bounds}: 3 passed (greedy short / medium = the goldens; logits at 80 rows: worst RMS 1.93x torch f16's); the opt variant gets the same tests in B10; iPhone 3B deferred) E2E model test vs the goldens (Mac 8B; iPhone 3B deferred)
  - Search online first: tests/models/test_llama3.py
- [x] B9 (2026-11-17 09:41: plan doc B9: the f16 opt layer op for op with *_q8_opt ops (rmsnorm_gemm_q8_opt on folded qkv, gemm_add_q8_opt for o / down, rmsnorm_gemm_swiglu_q8_opt on gateup, embedding_q8_opt, lm_head_last_q8_opt); per M: K-split int8 GEMV / few-row MMA / dequant scratch + steel; fold_checkpoint_q8) Fusion plan (int8 decode GEMVs with rmsnorm / SwiGLU / residual fused like f16, quantized LM head)
  - Search online first: MLX qmv kernels, llama.cpp mul_mv_q8_0
- [x] B10 (2026-11-17 09:50: tests/kernels/test_q8_gpu.py 70 passed (M = 1 GEMV on all 6 shapes, M > 1 dequant + steel; 1 build fix); fold_checkpoint_q8 + the q8 opt graph (embedding_q8_opt, rmsnorm_gemm_q8_opt, rope_kv_opt, attention, gemm_add_q8_opt, rmsnorm_gemm_swiglu_q8_opt, lm_head_last_q8_opt, tail pruning); test_8b_q8_opt_{greedy,logit_bounds}: 3 passed; few-row MMA path -> B11; 09:44: written: Metal lk_q8_gemv_ks<SG, R[, swiglu]> (K-split int8 GEMV, s * sum(xq) + b * sum(x) per 16-byte lane slice), host Q8Psos / runGemmAddQ8 / runRmsGemmQ8 (M = 1 GEMV, M > 1 dequant scratch + steel), ops gemm_add_q8_opt / rmsnorm_gemm[_swiglu]_q8_opt, setting f16.q8_gemv; next: op tests, fold, opt graph; llama.cpp Q8_0 decode 33.5 / 39.3 / 43.2 / 50.3 ms is the target) Fused kernels implemented + tested
  - Search online first: the f16 opt kernels' tests
- [x] B11 (2026-11-17 12:58: DONE (first pass; further work in B12 / B14). Recorded iPhone 3B (verify short / medium identical): prefill 16 / 128 / 512 / 2048 = 42.40 / 106.71 / 381.51 / 1415.85, decode C=128 / 1024 / 4096 / 8192 = 31.70 / 32.83 / 36.90 / 40.28 ms vs the fastest (llama.cpp 56.74 / 122.08, MLX Swift 387.42 / 1508.00, decode llama.cpp 32.48 / 33.33 / 36.59 / 40.81): ahead on 7, decode C=4096 0.8 % behind (36.10 in the A/B: noise level, thin); iPhone 1B f16 decode re-recorded with full GQA: 19.89 / 20.35 / 21.43 / 22.72 ms (C=8192 was 23.48); Mac kernel tests 2835 passed; 12:55: full GQA A/B: iPhone 1B decode C=8192 -2.9 % (kept on the iPhone), Mac 8B q8 G = 4 neutral-to-worse (C=16384 31.55 vs 30.22) -> llama3 runtime_options.json mac-gpu full_gqa = 0; f16.attn_decode_un 8 / 16: no gain on either device (4 stays); recording the iPhone 3B q8 (8 cases) + the iPhone 1B f16 decode (token-io) with the final defaults; 12:37: decode attention ran G = 1 for the 3B (3 q heads per kv head: G was 2 if the group is even else 1) -> every K / V row read 3x; new G = 3 / 4 kernels + f16.attn_decode_full_gqa (default 1): iPhone 3B decode C=4096 / 8192 = 36.10 / 40.25 (rep 40.21) vs 37.39 / 47.16 with it off -> ahead of llama.cpp 36.59 / 40.81; attention tests 314 passed (+ 3B / 1B / 8B decode shapes); new f16.attn_decode_un (4 / 8 / 16 keys per simdgroup step; research: llama.cpp keeps 32 keys of loads in flight) tests pass with each; next: A/B full GQA (G 4 vs 2) on the f16 1B / 8B and q8 8B, UN on the phone; settings sweep (ne4, key splits) gave nothing; 12:30: iPhone decode: GEMV shapes all noise (bandwidth-bound); C=128 / 1024 = 31.6 / 33.0 ms (ahead of llama.cpp 32.48 / 33.33); C=4096 / 8192 behind (37.5 / 47.2 vs 36.59 / 40.81): profile: decode attention 15.7 ms at 60 GB/s (HD 128) -> attention settings A/B on the phone + research agent (llama.cpp flash_attn_ext_vec, MLX sdpa_vector); 12:27: iPhone split SwiGLU on the tensor f32 kernel: prefill 128 / 512 = 106.07 / 381.21 ms -> ahead of llama.cpp 122.08 / MLX Swift 387.42 (iPhone 3B prefill now ahead on all 4); next: iPhone decode (36.4 / 33.1 / 37.5 / 47.3 vs llama.cpp 32.5 / 33.3 / 36.6 / 40.8): GEMV shape A/B running; 12:26: shared-B tile q8s: worse (128 156.0 vs 122.8, 512 543.2 vs 438.2) -> off; profile iPhone prefill 512: the fused SwiGLU tensor GEMM 245 ms at 5.67 TF/s vs 7.7 for the plain ones -> split SwiGLU with a float-output tensor q8 GEMM (Apple10+); Mac tests 416 passed; iPhone deploy + tests + bench running; diary llama3-q8-iphone-gpu.md; 12:22: lk_f16t_gemm_q8_nax on the iPhone: op tests 396 passed on the phone, verify OK; prefill 128 / 512 / 2048 = 123.19 / 437.79 / 1402.15 ms (was 287.4 / 1099.6 / 1425.9; llama.cpp 122.1 at 128, MLX Swift 387.4 at 512, 1508 at 2048); the 512 gap: B re-dequantized per 32-row block -> ported the w12 shared-B-tile kernel (lk_f16t_gemm[_swiglu]_q8s_nax, 128 x 128, one dequant per 128 rows; f16.q8_tensor_shared_min_rows); iPhone tests + A/B running; 12:13: iPhone 3B prefill: f16.q8_direct_max_rows=1 (dequant + the f16 tensor GEMM) 128 / 512 = 226.66 / 742.62 ms vs direct steel 287.25 / 1099.32 (still far from llama.cpp 122.1 / MLX Swift 387.4: the per-call dequant of the whole model dominates) -> new lk_f16t_gemm[_swiglu]_q8_nax (the w12 tensor kernel with an int8 B loader, Apple10+ only, f16.q8_tensor_max_rows default 1024); Mac tests 399 passed; LokiHost redeploy + iPhone op tests + prefill bench running; MLX Swift decode C=8192 on the 3B: died again alone (phone memory) -> unsupported; 12:10: Mac re-recorded (30 s): prefill 39.24 / 230.16 / 849.46 / 3928.63, decode 23.74 / 24.58 / 25.46 / 29.48 ms (decode C=128 a tie with MLX 23.80); iPhone 3B first lokinfer run (verify short / medium identical, not recorded): prefill 16 / 128 / 512 / 2048 = 42.38 / 287.44 / 1099.59 / 1425.88, decode 36.35 / 33.13 / 37.52 / 47.27 ms -> ahead at prefill 16 / 2048; 128 / 512 far behind (the direct q8 GEMM is steel-only, the iPhone's f16 GEMMs use tensor ops: next = dequant + tensor GEMM on iphone-gpu), decode behind llama.cpp 32.5 / 33.3 / 36.6 / 40.8 (GEMV shape tuning on the phone next); 12:00: f16.q8_gemv 4x2 vs 8x1 (tune ranked 4x2 -11 % but all variants ~30 ms in one process) re-checked in separate processes: 8x1 22.83 / 24.16 / 25.45 vs 4x2 23.33 / 24.91 / 25.64 ms -> 8x1 stays; lesson in the diary; 11:51: decode means of 2 alternating rounds: lokinfer 23.44 / 24.24 / 25.31 vs MLX 24.23 / 25.01 / 26.01 ms (ahead ~3 %, thin: round 2 a near-tie); profile decode C=1024 at 94 % of speed of light (qkv 303 GB/s and attention the only headroom, ~1.2 ms); f16.q8_rms_gemv_fused (rmsnorm folded into the q8 GEMV): +14.5 % -> off; 11:39: decode re-measure (separate processes, alternating, 30 s cool-down): round 1 lokinfer C=128 / 1024 / 4096 = 22.53 / 23.41 / 24.54 vs MLX 23.86 / 25.52 / 26.01 ms (ahead 6-8 %); round 2 lokinfer 24.34 / 25.06 / 26.07 (the Mac ~7 % slower: other user processes active), MLX round 2 running; 11:29: with the split SwiGLU on: q8 opt model tests 3 passed; bench (30 s cool-down) prefill 128 / 512 / 2048 = 230.56 / 851.61 / 3813.22 ms -> prefill 128 now ahead of llama.cpp 241.1 (-4.4 %); next: re-measure decode interleaved vs MLX (recorded C=128 24.63 vs MLX 23.80; earlier runs 23.1-23.2), then record all 8; 11:10: f16.q8_swiglu_split (gate|up as one float-output lk_q8_gemm_*_f32 over the 2N rows + lk_f16o_swiglu_rows, row chunks of the 36 MB buffer): tune -2.0 % at prefill 128 -> default on up to 1024 rows; op tests 335 passed (chunked shape 640 x 1024 x 2 x 8192 included); model tests + bench briefly blocked by a forgetmenot setup change (fixed 11:16: FMN_PROJECT = lokinfer for this session); 11:02: recorded the Mac q8 bench (30 s cool-down): prefill 39.66 / 243.71 / 886.49 / 3815.14, decode 24.63 / 25.12 / 26.56 / 30.07 ms (decode C=128 read 23.1-23.2 in earlier runs: re-measure interleaved vs MLX 23.8); research agent #2 (MFA occupancy rule ~9 TGs / core, MLX qmm_splitk ~512 TGs, llama.cpp mul_mm 8x8-block layout): f16.q8_splitk (new lk_q8_gemm_sk + the f16 sk reduce) tuned 0 / 256 / 384 / 512: neutral (+-1 %) at 128 and 512 -> occupancy is not the limiter, kept off; next: f16.q8_swiglu_split (the 121 ms SwiGLU GEMM as one float GEMM over the 2N rows + swiglu_rows, as the f16 path at <= 160 rows), then a q8 port of the llama.cpp mul_mm structure (lk_f16o mul_mm kernel exists); 10:33: f16.q8_half_dequant (exact bytes -> half + half fma): bit-identical to the float path (new test), tune +0.7 / +0.8 % at 128 / 512 -> kept as an option, default off; f16.q8_tile_big 128x64 (4x2 sg) / 128x32: +7.6 / +8.3 % at 128, 512 tie -> 64x64 stays; 3 local tries without a win -> back online (research agent on the M = 128 dequant-GEMM limiter: llama.cpp mul_mm's 8x8-block threadgroup layout, MLX steel / qmm, split-K, occupancy); 10:21: full bench with the new defaults: prefill 16 / 128 / 512 / 2048 = 43.9 / 250.3 / 938.4 / 3873 ms, decode 23.14 / 24.39 / 25.12 / 29.78 -> ahead everywhere except prefill 128 (250.3 vs llama.cpp 241.1); profile prefill 128: q8 GEMMs 7.0-7.7 TF/s vs f16 lokinfer 9.5 (f16 prefill 128 = 202 ms) -> the B loader's dequant costs; tried f16.q8_prefetch (next tile's bytes into registers before the MMA, llama.cpp-style): +2.7 % at 128, +4.8 % at 512 (tune, interleaved) -> removed; next: f16.q8_half_dequant (exact (q | 0x6400) - 1024 + half fma, MLX / llama.cpp trick) with a bit-exactness test; 10:10: lk_q8_gemm_fr (few-row 8x8 MMA, int8 straight into registers, llama.cpp PR #29869 structure; f16.q8_few_max_rows default 16; op tests 172 passed): prefill 16 = 39.9 ms (ahead of llama.cpp 52.6); model tests still pass; prof target llama3_8b_q8_{prefill,decode} added; prof-lokinfer tune at prefill 128 (hot GPU, interleaved): q8_big_min_rows 64 -14 % vs 256, bk / small tile noise -> defaults big from 64 rows, direct up to 1024 rows (dequant + f16 GEMM above); bench 128 with big 64: 244.8 ms (llama.cpp 241.1: still behind ~1.5 %); full bench with the new defaults running; 10:00: lk_q8_gemm (steel + a B loader dequantizing int8 tiles to half in threadgroup memory, MLX qmm_t's design; settings f16.q8_direct_max_rows / q8_big_min_rows / q8_tile_small / q8_bk; op tests 120 passed): prefill 16 / 128 / 512 / 2048 = 85.3 / 267.4 / 882.9 / 4055 ms (was 154.9 / 287.4 / 1022.2 / 3832): 512 now ahead of llama.cpp 1003.1; 2048 worse than the dequant path (still ahead of MLX 4528) -> rule: dequant above ~1024 rows; research agent (MLX quantized.h / llama.cpp PR #29869 mul_mv_mma, MLX #4621 / #4826): M <= 16 needs llama.cpp's register-fragment few-row MMA (no threadgroup staging), M = 128 llama.cpp mul_mm 64x32x32 tile; tile variants next; 09:53: first bench (bench_llama3.py --size 8b-q8, new option): decode C=128 / 1024 / 4096 / 16384 = 23.23 / 24.39 / 25.30 / 30.66 ms (ahead of MLX 23.8 / 25.0 / 26.0 / 32.3), prefill 2048 3832 ms (ahead of MLX 4528); behind: prefill 16 154.9 (llama.cpp 52.6), 128 287.4 (241.1), 512 1022.2 (1003.1): the M > 1 path dequantizes every weight to an f16 scratch (8 GB -> 16 GB written + read per pass); next: few-row q8 MMA (M <= 16) + a dequantizing B loader in the steel GEMM (MLX qmm_t / llama.cpp mul_mm design); researching online first) First kernel optimization pass
  - Search online first: docs/model-inference-optimization-guide.txt, prof-lokinfer
- [x] B12 (2026-11-17 13:35: DONE: certified 8-bit head on the iPhone: decode 31.7 / 32.7 / 36.1 / 40.35 -> 30.81 / 31.90 / 35.21 / 39.50 ms (2 rounds, identical), recorded (--token-io, verify short / medium identical): 30.80 / 31.87 / 35.30 / 39.46 vs llama.cpp 32.48 / 33.33 / 36.59 / 40.81 (ahead 2.0-5.2 %); the Mac stays dense (certified +0.5..+2 ms: the screen pass is ALU-bound); Mac decode re-record: 24.06 / 24.52 / 26.03 / 29.43 (C=128 noisy: 22.5-24.3 across runs vs MLX 23.80) -> B14: qkv-only rmsnorm fold A/B (f16.q8_rms_gemv_fused = 2) running; 13:15: study (240 real decode states, 3B tied int8 head): coarse screens from the int8 codes: 6-bit survivors median / p99 / max 3 / 35 / 54, 5-bit 12 / 401 / 686, 4-bit useless (42 % > 2048); built lm_head_argmax_cert_q8_opt (the f16 6-bit screen / select / argmax + lk_q8_cert_rescore_ks: the dense q8 head's per-row arithmetic), cert_tables_q8 (codes from the exact dequantized weights; norms[0] = ||A_row||, A = |s q| + |b|: covers the q8 kernel's s sum(xq) / b sum(x) cancellation in the rounding term), the token-io q8 graph; kernel tests 5 passed (incl. the 128256 x 3072 shape, ties, fallback), 8B certified decode = goldens (short / medium); test bug found: each test re-loaded the weights (3 copies of 8.5 GB -> GPU timeout) -> one module fixture; iPhone deploy + tests + dense vs certified A/B running; 12:58: started: the LM head is 12 % of the iPhone 3B decode (tied int8 embedding, 394 MB per token, 3.7 ms at 113 GB/s) -> a certified head for 8-bit (the f16 port's screen + exact rescore: -12 % on the iPhone 1B decode); research first) First model optimization pass (runtime options per device)
  - Search online first: models/llama3/runtime_options.json, docs/autotuning.md
- [x] B13 (2026-11-17 12:58: Mac 8B (bench_llama3.py --size 8b-q8 --record, 30 s cool-down) + iPhone 3B (bench_llama3_iphone.py --size 3b-q8 --record) recorded with the baselines (llama.cpp Q8_0, MLX / MLX Swift; Core AI unsupported); perfdb DEFAULT_META has both models) Benchmarks on the dashboard
  - Search online first: bench/perfdb.py DEFAULT_META
- [x] B14 (2026-11-17 14:06: DONE: Mac decode settled: medians of 3 interleaved rounds lokinfer 22.85 / 23.76 / 24.68 / 30.77 vs MLX 23.95 / 24.81 / 26.01 / 31.82 ms (recorded both); decode at ~94 % of its bound; 2026-11-17 13:46: qkv-only rms fold: off 23.71 / 24.09 / 25.38 vs on 24.42 / 24.80 / 25.22 ms (3 rounds) -> not kept; Mac noise ~1 ms run to run: 3 interleaved lokinfer / MLX decode rounds running (median -> record both); 13:35: started: Mac decode C=128 is the thin case (noise 22.5-24.3 vs MLX 23.80); decode at 94 % of speed of light; qkv (303 GB/s) the one GEMV below bandwidth: rmsnorm fold for qkv only, 3-round A/B) Kernel optimization to the best (the user's goal: beat the fastest frameworks)
  - Search online first: per kernel: MLX qmv / qmm, llama.cpp q8_0 Metal, metal-flash-attention
- [x] B15 (2026-11-17 14:06: DONE: ahead of the fastest baseline on all 16 cases: Mac prefill 39.2 / 230.2 / 849.5 / 3928.6 vs llama.cpp 52.6 / 241.1 / 1003.1, MLX 4528.3; decode above; iPhone prefill 42.4 / 106.7 / 381.5 / 1415.9 vs llama.cpp 56.7 / 122.1, MLX Swift 387.4 / 1508.0; decode (certified head) 30.8 / 31.9 / 35.3 / 39.5 vs llama.cpp 32.5 / 33.3 / 36.6 / 40.8) Model optimization until lokinfer beats the fastest baseline on every case
  - Search online first: docs/impl-notes/beating-llama-cpp.md, the Llama f16 diary
- [x] B16 (2026-11-17 15:17: audit pass: kernel diaries (new kernel-q8-gemm-gemv.md; decode attention; f16 thin tile), model diaries in the README's format, diary index, baselines § 9 / 9b, iphone-baselines Llama section, profiling targets, correctness 8-bit rules, benchmarking decode-A/B rule, dashboard main page -> the 8-bit models; 14:06: DONE: + time-accounting.md, model-inference-optimization-guide-details.txt, worklog, plan doc closed; 2026-11-17 13:48: in progress, alongside B14's interleaved decode rounds: new docs/models/llama3-8bit.md (format, use, kernels per regime and device, correctness, both performance tables; Mac decode row after the rounds), llama3.md + README links, baselines.md row, runtime.md (the q8 / attention settings), kernels/gemm.md 8-bit section, kernels/attention.md (full GQA), big-models.md (re-load in tests), how-to-port-model-details.md (device regimes, quantized weights, head-count mismatches, in-process tune trap); plan doc closed at the end) Final doc sweep + docs/models/llama3.md 8-bit section

## Llama 3 4-bit port (user, 2026-11-18 11:15; method: docs/how-to-port-model.txt; each item through docs/implementation-instructions.txt)

Models (user's choice, MLX affine 4-bit, group 64): Mac `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`, iPhone
`mlx-community/Llama-3.2-3B-Instruct-4bit`. Forward pass only. **Goal (user): "optimize the hell out of this model
and beat the fastest reference frameworks"**: steps 14-15 (C14 / C15) required, on both devices. Builds on the 8-bit
port (same graph, *_q8_opt op family, certified head). Plan + status: `impl-notes/llama3-q4-port-plan.md`.

- [x] C0 (2026-11-18 11:18: this section, the dashboard item, impl-notes/llama3-q4-port-plan.md) Todo list (this section + the dashboard TODO) and the plan doc
- [x] C1 (2026-11-18 11:18: U32 [out, in / 8] low nibble first, f16 s / b [out, in / 64], 4.5 bits / weight (s / b = 11 % of the bytes); embed + 8B head 4-bit, 3B tied; 8B 4.52 GB, 3B 1.81 GB; decode ~4.3 GB / token on the 8B; plan doc C1; kernel details from the research agent feed C3) Study the format: MLX affine 4-bit (8 nibbles per uint32, low nibble first; f16 scales / biases per 64), which layers are 4-bit, the 8B untied head / 3B tied embedding
  - Search online first: mlx `quantized.h` (qmv_fast / qmm_t for bits=4, the 4-bit dequant tricks), mlx-lm `utils.py` quantize, the two HF repos' config.json
- [x] C2 (2026-11-18 11:20: reference_q8.py takes the 4-bit checkpoints (sizes 8b-q4 / 3b-q4; packed uint8 [out, in / 2], unpacked in dequantize, width from the shapes); dequant = mx.dequantize(bits=4) bit for bit (3B q_proj 3072 x 3072); mlx-lm's tokens are checked by the MLX baseline's verify in C6) Reference: torch q4 (unpack + dequant in the compute dtype) through the shared R.forward / R.greedy, checked against mlx-lm's tokens and mx.dequantize bit for bit
  - Search online first: `mx.dequantize` bits=4 semantics, mlx-lm generate
- [x] C3 (2026-11-18 11:22: plan doc C3: MLX qmv_fast bits 4 (8 B / lane / row, pre-scaled x + uint16 masks, no shifts), affine_qmv_mma (PR #4787) for 3-16 rows, qmm_t 4-bit loader, NAX staged schedule; llama.cpp q4_0 GEMV / mul_mv_mma_q4_0 / mul_mm; baseline = llama.cpp Q4_0 (fastest 4-bit type on Metal), MLX, Core AI 4-bit if a Llama export runs) Study for the port: what the 8-bit port gives vs what is new (nibble unpack in GEMV / few-row MMA / steel loader / tensor loader, a 4-bit certified head, 2x less weight traffic -> decode moves toward attention / overheads)
  - Search online first: llama.cpp Q4_0 Metal (kernel_mul_mv_q4_0_f32, mul_mm q4_0 dequantize_q4_0), MLX qmv_fast bits=4, llama.cpp PR #29869 few-row MMA q4_0
- [x] C4 (2026-11-18 11:20: bench/perfdb.py DEFAULT_META Llama-3.1-8B-Instruct-4bit / Llama-3.2-3B-Instruct-4bit, the 8-bit cases) Important shapes: the same cases as the 8-bit port (8B Mac prefill 16-2048, decode C to 16384; 3B iPhone prefill 16-2048, decode C to 8192); perfdb DEFAULT_META entries
  - Search online first: bench/perfdb.py DEFAULT_META (8-bit entries), llama-bench 4-bit cases
- [x] C5 (2026-11-18 11:54: q4_3b_* (9 min) + q4_8b_* (19 min): torch f16 tokens = the f64 argmax at every position (min gap 3B 0.0093, 8B 0.0036)) Golden data: goldens.py --format q4 (float64 on the exact dequantized weights + torch f16 on the f16-rounded dequant), 8B + 3B
  - Search online first: docs/correctness-testing.md "Model-level 8-bit rules", models/llama3/goldens.py
- [x] C6 (2026-11-18 20:55: DONE: MLX / MLX Swift, llama.cpp Q4_0 on both devices, Core AI Mac (iPhone Core AI not run: the phone was away at the time; MLX Swift re-run 20:20 confirmed its numbers) 2026-11-18 11:54: iPhone recorded: llama.cpp Q4_0 prefill 53.7 / 118.9 / 431.9 / 1844.8, decode 19.74 / 20.59 / 23.46 / 27.73 ms (verify differs: another quantization); MLX Swift 4-bit (verify = the goldens) prefill 86.5 / 116.7 / 349.6 / 1403.0, decode 18.06 / 19.11 / 22.31 / 26.88 ms (C=8192 runs at 4 bits); first try killed (signal 9) by the LokiHost watchdog -> stopped it; Mac MLX + llama.cpp Q4_0 next, Core AI 4-bit (macOS-platform export, compression 4bit) to try) Baselines (top candidates only): Mac MLX (these checkpoints), llama.cpp Q4_0 (4.5 bits / weight, same budget); Core AI if it has an int4 preset; iPhone MLX Swift, llama.cpp Q4_0
  - Search online first: llama.cpp quantize Q4_0 vs Q4_K speed on Metal, coreai-models int4 / palettization presets, mlx-swift-lm 4-bit loading
- [x] C7 (2026-11-18 11:54: dequant_q4 op CPU + GPU (21 tests); model.py sizes 8b-q4 / 3b-q4 (BITS, op family per width, basic graph through dequant_q4, cert tables unpack nibbles); basic 8B passes C8's tests) Basic implementation: dequant_q4 op (CPU + GPU, exact f16 like dequant_q8), the basic graph through it; op tests
  - Search online first: MLX affine dequantize bits=4 reference, lokinfer dequant_q8
- [x] C8 (2026-11-18 12:22: Mac tests/models/test_llama3_q4.py 8 passed (basic + opt greedy = the goldens, logit bounds, certified-head decode); iPhone 3B bench verify short / medium: 64 tokens identical) E2E model test vs the goldens (Mac 8B basic; iPhone 3B through bench_llama3_iphone verify)
  - Search online first: tests/models/test_llama3.py (8-bit tests)
- [x] C9 (2026-11-18 11:35: plan doc C9: the 8-bit opt graph op for op with *_q4_opt on the same fold; the dequant scratch above 1024 rows to revisit (4x the weight bytes at 4 bits)) Fusion plan: the 8-bit opt graph op for op with *_q4_opt ops (same fold), certified 4-bit head
  - Search online first: MLX qmv bits=4, llama.cpp mul_mv_q4_0
- [x] C10 (2026-11-18 11:54: DONE: BITS = 4 on every q8 kernel (GEMV with MLX's pre-scaled-x nibble dot, cert rescore, steel + LkQ4LoaderB, split-K, few-row, tensor-op loader, embedding); host prepareQBits; *_q4_opt ops; op tests 445 passed on the Mac and the iPhone at the first run; model tests pass) Fused kernels implemented + tested (q4 GEMV, few-row, steel loader, iPhone tensor loader, split SwiGLU)
  - Search online first: tests/kernels/test_q8_gpu.py, docs/optimization-diaries/kernel-q8-gemm-gemv.md
- [x] C11 (2026-11-18 20:55: DONE: GEMV shapes Mac 4x2v32 (microbench), iPhone 4x4 (v32 on the phone 20:55: 4x2v32 18.78 vs 4x4 18.74 ms, 4x4v32 21.12: keep 4x4); tensor GEMM 64x64 tiles on the iPhone 2026-11-18 13:08: iPhone taken by the user (13:05; /tmp/lokinfer-phone-disabled): Mac only. f16.q4_gemv 4x4 + 4x4 LM head; 32-values-per-lane GEMV (v32) + separate f16.q4_gemv_swiglu; a GEMV microbench (stable within 2 %, the Mac's e2e is bimodal) -> mac-gpu 4x2v32 / 4x2v32: SwiGLU 289 -> 328 GB/s, in-model 340; decode C=1024 profile 14.56 ms (MLX 15.1-15.6 interleaved); iPhone: tensor half dequant kept (-2 %), 128 x 128 tile and MLX-staged tile reverted (2x slower); 3 interleaved Mac rounds vs MLX / llama.cpp running) First kernel optimization pass
  - Search online first: docs/model-inference-optimization-guide.txt, prof-lokinfer, MLX qmv_fast / llama.cpp q4_0 tile shapes
- [x] C12 (2026-11-18 20:55: DONE: token-io dense head, attention_rope_kv_opt, half dequant, rms fold (Mac qkv), gate-up paired SwiGLU (iPhone) 2026-11-18 14:46: 4-bit token-io = dense head + argmax (iPhone -4.5 %); attention_rope_kv_opt (RoPE + KV write in the decode attention prologue, bit-identical; Mac decode -2.5 %); f16.q4_half_dequant default on (few-row at 16 rows -16 % SwiGLU); rmsnorm fold / early commit / G = 4: no gain (diaries); interleaved rounds after all of it running) First model optimization pass (runtime options per device, certified 4-bit head)
  - Search online first: models/llama3/runtime_options.json, docs/autotuning.md
- [x] C13 (2026-11-18 15:40: Mac recorded from interleaved medians (lokinfer / llama.cpp / MLX) + Core AI (one run): lokinfer prefill 35.86 / 231.86 / 859.46 / 3912.97 (ahead on all 4), decode (token-io) 14.54 / 15.22 / 16.61 / 21.46 vs MLX 14.43 / 15.33 / 16.33 / 21.36 (+-2 %); iPhone baselines recorded, lokinfer provisional (the first full run; the phone was taken back); perf/pages.json main page -> the 4-bit models) Benchmarks on the dashboard (both devices, with the baselines)
  - Search online first: bench/perfdb.py DEFAULT_META
- [x] C14 (2026-11-18 20:55: DONE: Mac + iPhone kernels at their measured best (decode GEMVs 95-98 % of DRAM; prefill tensor GEMMs ~4.0-4.25 TF/s on the phone, every restructuring tried in the diaries) 2026-11-18 15:47: Mac: prefill ahead on all 4 (interleaved medians, recorded); decode (token-io) at MLX's level (+-2 %) -> more: attention keys per split rule (C=4096 -14 %, 16384 -4 % microbench), one split + direct output at <= 256 keys (-0.1 ms at C=128), qkv rmsnorm fold (f16.q4_rms_gemv_fused = 2, -5 % on qkv); tried without gain: row-split GEMV (MLX geometry), shuffled scale / bias loads, 7-simdgroup splits (diaries); research: no published M2 Max 8B 4-bit decode above ~70 tok/s (we and MLX ~69); token-io rounds vs MLX running) Kernel optimization to the best
  - 2026-11-18 20:45: iPhone prefill 512 closed: gate-up paired SwiGLU tensor kernel (f16.q4_swiglu_gu, -6.4 %) + 64 x 64 plain tiles (f16.q4_tensor_tile, -2 %): recorded 36.46 / 92.71 / 344.92 ms (MLX Swift re-run 348.8-349.2): ahead on all 8 iPhone cases; shared-B tile at 4 bits and fused SwiGLU measured worse. Left: re-record prefill 2048 on a cool phone (a warm run recorded 1418.4; the cool run was 1378.7; retry loop running, the phone went unreachable 20:45)
  - iPhone (phone back 2026-11-18 18:15): recorded 36.47 / 99.44 / 373.69 / 1382.60, decode 17.55 / 18.73 / 22.01 / 26.27 ms (verify identical): ahead on 7 / 8; left: prefill 512 (373.7 vs MLX Swift 349.6; the tensor loader's per-row fragment reads = metal-perf's slow 'rowwise' pattern (273 vs 363 GB/s on the Mac): a fold-time tiled repack is the next idea), v32 GEMV shapes on the phone
  - Search online first: per kernel: MLX qmv / qmm bits=4, llama.cpp q4_0 Metal, metal-flash-attention
- [x] C15 (2026-11-18 20:55: DONE: ahead of the fastest baseline on every case on both devices (dashboard 8 / 8 + 8 / 8); iPhone prefill 2048 re-recorded cool 1357.88 (the warm 1418.4 replaced) 2026-11-18 20:45: iPhone: ahead on all 8 after the prefill-512 work (re-record of 2048 pending); 17:20: Mac DONE: ahead of the fastest baseline on all 8 cases (recorded): prefill 35.86 / 231.86 / 859.46 / 3912.97 vs 40.24 / 240.70 / 907.85 / 4196.27, decode 14.05 / 14.41 / 16.55 / 21.40 vs MLX 14.47 / 16.06 / 17.42 / 21.90 (final interleaved rounds); iPhone: waits for the phone (C14 sub-item)) Model optimization until lokinfer beats the fastest baseline on every case
  - Search online first: docs/impl-notes/beating-llama-cpp.md, the Llama 8-bit diaries
- [x] C16 (2026-11-18 20:55: DONE: iPhone numbers in docs/models/llama3-4bit.md, README, diaries, guide details, worklog; 2026-11-18 16:43: done for the Mac part: docs/models/llama3-4bit.md (format, kernels, graph choices, both tables), README + llama3.md links, plan doc, diaries (llama3-q4-mac / -iphone, kernel-q8-gemm-gemv, kernel-decode-attention), baselines.md § 9c, iphone-baselines (4-bit + watchdog), gemm / attention / runtime / profiling / correctness docs, how-to-port-model-details, guide details, time-accounting, worklog; final iPhone numbers to add when the phone is back) Final doc sweep: docs/models/llama3-4bit.md, diaries (model + kernel), details docs, dashboard main page

- [x] C17 (2026-11-18 21:30: DONE: recorded MLX Swift release (3.33.0, MLX 36969c0: same speed, verify now differs from the goldens) and MLX Swift main (MLX 14dc9c6 with #4682; needed regenerated JIT sources via mlx-swift tools/update-mlx.sh + the mlx-c window_size line; verify = goldens): prefill 22.60 / 99.55 / 337.78 / 1373.92, decode 18.06 / 19.08 / 22.29 / 26.72 -> lokinfer 6 / 8: behind at prefill 16 (36.46 vs 22.60, 1.6x) and 512 (344.92 vs 337.78, 2 %)) Re-baseline MLX Swift on the iPhone with the newest MLX, then re-check every case
  - Search online first: ml-explore/mlx PR 4682 (split-K transposed quantized matmul on NAX), mlx / mlx-swift / mlx-swift-lm releases, mlx-c main
- [x] C18 (2026-11-19 09:40: DONE: lk_f16t_gemv[_gu]_q4_nax (inspired by MLX main affine_qmv_nax: k-permuted fragments, 16-byte loads per lane, 8 simdgroups over K, no staging): prefill 16 23.75 -> 20.81 ms recorded (MLX main 22.60); 2026-11-18 22:00: 16-row tensor tiles for 2-16 rows (f16.q4_tensor_small_rows = 16, plain 16x64 + gate-up paired 16-row kernel): 36.46 -> 23.35 ms recorded (verify OK), MLX main 22.60 (3 % behind); 32-column tiles no gain (23.54 vs 23.59); the kernels now run 79-84 GB/s = the phone's row-wise access-pattern ceiling (81 GB/s, prof-lokinfer-v2 access-pattern): 22:25: the cooperative / tiled loader as MLX's staged structure (q4st kernels, f16.q4_staged_max_rows): 30.4 vs 23.3 ms (512: 752 vs 348): off; 3 local tries without a win -> research next: how MLX feeds NAX tensor ops from threadgroup memory) iPhone prefill 16 vs MLX main (36.46 vs 22.60 ms): our 2-16-row path reads the 1.8 GB of weights at ~45 % of DRAM (MLX ~72 %); port / beat #4682's split-K NAX quantized matmul (16-row simdgroup schedule, fp32 partials + steel_gemm_splitk_accum)
  - Search online first: MLX main mlx/backend/metal/kernels/quantized_nax.h (affine_qmm_t_nax_splitk) + quantized.cpp dispatch (PR 4682), PR 3863 (16-row tile for M <= 16), llama.cpp few-row mul_mm
- [x] C19 (2026-11-19 09:40: DONE: recorded 309.26 ms at 512 (MLX main 337.78), 128 80.58 (99.55), 2048 1350.33 (1373.92); iPhone 8 / 8 vs MLX main; 2026-11-18 23:00: the staged 4-bit kernels re-done after studying MLX's source (vector A loads from clamped rows, idle simdgroups skip MMAs, no lambdas): prefill 512 346.8 -> 315.5 ms, 128 93.7 -> 83.4 in A/B (MLX main 337.8 / 99.6); default for 17-1024 rows; recording pending the phone op tests) iPhone prefill 512 vs MLX main (344.92 vs 337.78 ms)
  - Search online first: MLX main quantized_nax.h at large M (qmm_t_nax staged / 64-row schedule), PR 4682's M = 512 numbers
- [x] C20 (2026-11-19 10:55: DONE: 5 interleaved rounds (Mac in desktop use): decode C=1024 lokinfer 15.06 vs MLX main 15.63, C=4096 16.53 vs 16.81 -> Mac 8 / 8 vs MLX main (recorded). Our rounds spread wider than MLX's (14.43-20.07 vs 15.18-16.67): sensitivity to desktop interference, open as a robustness item; 2026-11-19 10:20: MLX main built (.venv-mlx-main, 0.32.5.dev+14dc9c6) and recorded as 'MLX main': prefill 44.87 / 254.61 / 918.73 / 4502.99 (slower than the release on this Mac), decode interleaved medians (3 rounds) lokinfer 13.86 / 15.20 / 16.40 / 21.32 vs MLX main 14.54 / 15.10 / 16.28 / 21.46 -> Mac 6 / 8 (behind by 0.7 % at C=1024 and 4096). (CORRECTED 10:50: the ~900 MHz was the overhead tool's measurement mode; in the bench both run at 1398 MHz; op microbenches: every lokinfer kernel as fast or faster than MLX main's) --power: MLX decodes at ~1396 MHz, lokinfer at ~840-980 MHz (our rounds swing 14.19-15.24 ms with the clock). Ruled out as the cause: GEMV shapes (clock 841-963), key splits (256 / 128 / 512: no gain), CPU spin-wait (gpu.wait_spin_ms=0: same clock), early commit (clock drops further). Profile C=4096: attention 202 GB/s (54 % SOL, +1.2 ms), qkv rms-folded GEMV 238 GB/s (+0.7 ms) = the kernel levers left. Paused 10:20: the Mac is in active desktop use (a run hit 519 MHz), timings unreliable; 00:15 started: the Mac baseline was MLX 0.32.4 (latest release); building MLX main 14dc9c6 into <baselines>/.venv-mlx-main (same packages otherwise); bench_llama3_baselines.py: LOKINFER_MLX_VENV / LOKINFER_MLX_LABEL to run and record it as "MLX main") Mac: re-baseline MLX with MLX main, re-check the 8 Mac cases
  - Search online first: MLX main commits since v0.32.4 touching quantized.cpp / quantized.h (non-NAX qmv / qmm paths on M2)

## prof-lokinfer-v2: the profiler in Rust (user, 2026-11-18 18:05; method: docs/implementation-instructions.txt; design: docs/prof-lokinfer.md)

Renamed 2026-11-19 (user): the Rust tool is now `prof-lokinfer` (tools/prof-lokinfer, crate tools/prof-lokinfer-rs), the Python tool `prof-lokinfer-legacy`; the items below keep the names of their time.

Same commands, flags, outputs and run format as prof-lokinfer (Python), plus Rust unit tests; then extensions inspired
by metal-perf (docs/impl-notes/research-metal-perf.md). Both tools are used side by side until v2 is deemed more
stable and better (user).

- [x] D0 (2026-11-18 18:12: docs/prof-lokinfer-v2.md (design, engine split, parity contract, crate layout, tests, extensions, plan verification); docs/profiling.md 'Two profilers' + a note in the 31 docs that mention the profiler) Plan + design doc (docs/prof-lokinfer-v2.md), todo, docs mention both tools
  - Search online first: clap / serde_json preserve_order, CPython float repr + json.dumps, math.fsum, random.Random MT19937
- [x] D1 (2026-11-18 18:25: python/lokinfer/prof/engine.py; commands hello / target_info / profile / overhead / tune_open..close / gpu_inspect / default_metallib / devices / trace_drive_start+stop / torch_profile / py_analysis + `workload` mode; replies on a private dup of fd 1, user logs as {"log"} lines) Python engine (lokinfer.prof.engine): JSON-lines server over stdin/stdout for everything that runs lokinfer / torch (targets, timed + profiled calls, IR passes, remote device, gpu_inspect, overhead measure, tune runner, workload loop, torch profile)
  - Search online first: python/lokinfer/prof/collect.py, overhead.py, tune/runners.py
- [x] D2 (2026-11-18 18:40: crate moved to tools/prof-lokinfer-v2-rs/ (the wrapper script needs the tools/prof-lokinfer-v2 name); argp.rs (argparse work-alike, no clap), cli.rs, engine.rs, paths.rs; wrapper tools/prof-lokinfer-v2 builds on demand; install-prof-tools.sh links it; serde_json float_roundtrip needed for exact float parsing) Rust crate (Cargo): CLI (every subcommand + flag), Python-compatible JSON / float formatting, statistics, MT19937
  - Search online first: CPython Objects/floatobject.c repr, Modules/_randommodule.c, Lib/statistics.py
- [x] D3 (2026-11-18 18:30: build_run byte-identical to Python on all 775 recorded lokinfer runs; Python 3.12+ sum() is Neumaier-compensated, ported) Analysis port (analysis.py: categories, signatures, FLOPs / bytes, SOL, aggregate, build_run, timeline, memory, dispatches, IR stats, torch run, compare)
  - 2026-11-18: src/analysis.rs ported (all functions; compare_runs ties ordered deterministically); 3 cargo tests vs Python values pass; full build_run JSON parity waits for D7.
  - Search online first: tests/tools/test_prof_analysis.py fixtures
- [x] D4 (2026-11-18 18:36: ls / compare identical; report.html identical on 31 runs; console summary + notes identical on 111 runs; live run mnist Mac GPU: same files, same run.json keys; viewer routes + path-traversal 404) Run / ls / compare / report / viewer (mlogs-viewer server) + collect orchestration
  - Search online first: viewer.py routes, report.py embedding
- [x] D5 (2026-11-18 18:38: metal.rs by agent (21 tests, parsers byte-identical); list / air / air-stats (--json) / source / info / regs identical to Python, stats / native differ only in pipeline-create timings; trace (Mac, 2 s Metal System Trace) + sample + devices run; iPhone trace / stats not run yet) Metal tools (list, air, air-stats, source, stats, native, regs, info), trace (xctrace record + summaries), sample, counters, devices
  - Search online first: metal.py, tests/tools/test_prof_metal.py
- [x] D6 (2026-11-18 18:36: tune/ + overhead.rs by agent (24 tests, logs + records byte-identical); live overhead / tune / autotune on mnist print the same lines as Python (test records removed from perf/tuning)) overhead, tune, autotune (space, strategies, successive halving, budget, rules, store, --apply)
  - Search online first: tune/*.py, tests/tools/test_tune.py
- [x] D7 (2026-11-18 18:52: cargo 18 lib + 15 metal + 24 tune tests; tests/tools/test_prof_v2_parity.py 9 tests (build_run fixtures + recorded runs, torch run, notes, compare, report, viewer JSON, ls / compare CLI, argparse errors, engine); tests/tools 82 passed) Tests: Rust unit tests (cargo test) + parity tests running both tools on the same fixtures / commands
  - Search online first: tests/tools/*.py
- [x] D8 (2026-11-18 19:00: independent review, 14 findings fixed (engine cwd, dead-engine SIGPIPE, SystemExit texts + multi-device skip rule, argparse chunks / short values / ambiguous prefixes / flag values / negative numbers, viewer port, NaN replies, tuner cleanup, run dir after measurement, ...); docs/prof-lokinfer-v2.md (engine, layout, tests, review, known differences), profiling.md, worklog, time-accounting) Review, docs, worklog
- [x] D9 (2026-11-18 18:55: peaks + access-pattern built (probe_read_gpu / probe_rows_gpu kernels, engine `probe`, perf/device_probes.json, tests/kernels/test_probe_gpu.py); measured Mac 363.6 GB/s, rowwise 76 % of tiled; iPhone 111.7 GB/s (first measured ceiling; LokiHost redeployed 82/82), rowwise 73 % of tiled. idle-gap built (engine `idle_gap` on real models): Mac GPU GPT-2 prefill 4.65 -> 30-40 ms and Kokoro 49.6 -> ~90 ms after >= 1.5 s idle. --power built (powermetrics per variant on run / overhead / tune / autotune; A/B clock differences visible); lines built (metal-tt keeps native DWARF: instructions per source line on the Mac, code bytes on the iPhone's A20 Pro, which applegpu cannot decode). gpudebug replay blocked: M2 Max unsupported ("GPU profiling requires Apple M3 / A17 Pro or later"), the iPhone needs the Xcode app running for remote capture / replay -> D11) Extensions from metal-perf: measured device peaks (Mac + iPhone via LokiHost), access-pattern probe over lokinfer's real read patterns, per-source-line code attribution, idle-gap check, GPU clock / power capture, gpudebug replay
  - Search online first: docs/impl-notes/research-metal-perf.md, metal-perf src/probe, src/dwarf
- [x] D10 (2026-11-18 20:58: DONE: closed with the option kept at its default (user); the app-side warm-up hook is not part of this work; 19:35: cause found + fixed in measurement: Mac = GPU clock + launch latency (one throwaway call -> +1.5 ms); iPhone = CPU clock (CPU kernels 7 -> 35 ms after 50 ms idle) + GPU clock; new runtime option gpu.wait_spin_ms (spin through GPU waits): iPhone +28 -> +1 ms after 50 ms idle, + one throwaway call -> +1 ms after 5 s; default stays 2 ms (user decision 2026-11-18); left: the app-side warm-up hook, when wanted) First-call latency after idle (found by D9 idle-gap, 2026-11-18): interactive calls after a >= 1.5 s pause cost 1.8x (Kokoro Mac +40 ms) to 7x (GPT-2 prefill); iPhone measured 2026-11-18 19:00: Kokoro 64.7 -> 92.5 ms after 50 ms idle, ~105 ms (+40 ms) after >= 0.5 s; split GPU clock ramp vs host-side driver work (Metal System Trace of one post-idle call), then try a pre-warm (a tiny dispatch when the user starts interacting / a low-rate keep-alive while a session is active) and measure its cost and win; report to the app side only with numbers
  - Search online first: Apple MPS tuning hints (empty command buffer up to 2.5 ms, keep the next command buffer queued), metal-perf book command-memory.md (pool shrink timer, 1 s), GPU DVFS ramp-up reports (CUDA cold-start threads), WWDC19 606
- [x] D12 (2026-11-19 11:30: lessons of the misleading clock comparison: `power -- CMD` (any framework's benchmark under the same sampler), a caveat line on every --power block, token-io Llama decode targets llama3_*_decode_tio (the recorded graph; the default decode targets build the logits graph), profiling.md section "Measuring clocks and comparing with other frameworks"; then the rename (prof-lokinfer-v2 -> prof-lokinfer, Python -> prof-lokinfer-legacy; wrappers, crate, build dir, install script, docs, tests)) Tool + doc fixes from where the tool misled; rename
  - Search online first: none (a lesson from our own measurement)
- [-] D11 (2026-11-18: dropped, user: skip this feature) gpudebug replay for in-model GPU counters on the iPhone (blocked: needs the Xcode app running for remote gpucapture / gpudebug; the Mac's M2 Max is too old for gpudebug profiling): capture LokiHost (MTL_CAPTURE_ENABLED=1, boundary = its command queue, count = command buffers per call), replay `profile run --gpu-state high --exec serial`, fetch counters / shader intervals, attach to the run's kernel table
  - Search online first: metal-perf src/gpudebug/session.rs + profile_args.rs (quirks: error: lines with exit 0, wait for disp0, no spaces in fetch paths), Apple gpudebug / gpucapture help, docs/impl-notes/research-metal-perf.md section 3 capture / profile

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



## DROPPED 2026-12-06 (user): the v0.0.3 full test on main (T) -- main too stale after the MLX removal; restart on next

## Full test + v0.0.3 tag (T) (user, 2026-11-29; method: docs/how-to-full-lokinfer-test.txt, vs v0.0.2)

- [~] T1 (2026-11-30: main got the runtime GPU-release fix; the 8-bit 8B tests pass alone but time out in init after
  the f16 8B in the same process -> own_process marker: held back and re-run in a fresh pytest process at the session
  end via exec (tests/conftest.py; a child process with the parent alive still paged): verified 6 + 8 passed;
  full Mac release tier on main running 17:22; T docs on main updated: correctness-testing.md, todo.md, worklog) Step 1: all tests, Mac + iPhone, release tier (--run-long)
  - Mac: unit 80 (+2 skipped), lit 30, pytest 8107 passed / 4 failed / 33 errors (32 min): the 8B Llama memory overlap
    (fixed: class-scoped f16 8B fixture, certified-head test frees its 16 GB), MNIST dynamic batch (pressure only),
    prof_runtime remote_gpu_inspect (73 s > 30 s timeout: fixed). To re-run: the 8B Llama files on an idle Mac.
  - iPhone: on-device C++ 82 passed (x2); pytest 6757 passed / 25 failed / 34 errors in 2 h 12 min (USB-transfer bound,
    T6): 32 = the 8B overlap, 3 = BrokenPipe in the hangs, 4 MobileNetV2 GPU + ~20 more to identify (re-run queued). Fixed on the way:
    LokiHost stopped accepting after a client disconnect (re-listen + errno log), Q8_0 shared-B `_hd` kernel names.
- [x] T2 (03:44: both automatic compares PASS: Kokoro 225 / 225, durations identical, Mac / iPhone vs Python median 0.99700 /
  0.99702 (baseline 0.99710); Qwen-ASR Mac + iPhone 55 / 55 identical to Python, WER 0; pages e2e-runs/*/2026-11-29/; listening + reading approved by the user) Step 2:
  Kokoro + Qwen-ASR E2E (automatic compares gate steps 3-4; the user's listening / reading in parallel)
- [x] RESUMED 14:04 (was paused 2026-11-29 ~10:10 (user: laptop + iPhone unplugged, Mac on battery: no timing; resume later). Left: the
  iPhone re-run of step 1's failing areas (it reached tests/models/test_kokoro.py: 1 F + 1 E there, then the USB link
  dropped at 03:50), the 8B Llama files on an idle Mac, then T3-T5. Nothing was recorded after 03:44.
- [ ] T3 Step 3: re-record every stale lokinfer row (both devices; baselines untouched). PAUSED 2026-11-29 16:52 (user:
  start L first). Left: iPhone Qwen opt + basic GPU/CPU + 5 Llama benches; Mac Qwen GPU re-record (quiet Mac); the
  iPhone pytest re-run of the failing areas (scratchpad rerun2.sh); step 4 A/B (ab_step4.sh, 4 rounds).
- [ ] T4 Step 4: key models vs v0.0.2 (perf/tags/v0.0.2.json), fix regressions, re-run what they touch
- [x] T4b (2026-11-29: repo swept after the details doc: tracked + untracked text, docs, code, perf data; only this line matched; now vendor-neutral) Vendor-neutral sweep of the whole repo (user)
- [ ] T5 Commit + tag v0.0.3 + bundle zip to iCloud my-apps/lokinfer/
- [~] T6 (2026-11-30: analysis done (scratchpad iphone_tier_plan.md): ~50 GB = kernel tests re-sending identical
  weights per variant, ~20-25 GB = KV caches read back after every Llama call; step 1 (inputs >= 256 KiB via the
  phone's content-addressed put_tensor + run2, tests/conftest.py on main) and step 2 (kv_on_device marker: Llama
  KV caches stay on the phone between calls) written; phone verification pending (user took the iPhone 17:09)) iPhone release-tier pytest <= 30 min (user: "30m on iPhone should be the max too"; 2026-11-29: 2 h+, 50+ GB
  over USB): per-test traffic log (tests/conftest.py LOKINFER_TEST_TRAFFIC), keep outputs on the phone, upload weights
  once, visible progress
  - Search online first: pytest-xdist / remote-device test sharding, llama.cpp test-backend-ops on device, MLX test
    strategy for iOS; transfer-minimizing test oracles (on-device comparison, checksums)

## Qwen3-ASR E2E audio pipeline (S) (user, 2026-12-08; plan docs/impl-notes/qwen3-asr-e2e-plan.md) — COMPLETE, user-approved 2026-12-13 (archived)

Each item and sub-item runs its own implementation-instructions cycle (user, 2026-12-08) and its own online research
right before its code (user: "at every step of the way ... also during implem"); docs (details doc, diaries, Qwen-ASR
docs, worklog) are updated at each step. Levels in order: S10 -> S11 -> S12 per device, every shape, never skip ahead.
Commits: one per finished implementation unit only (plans / docs fold into the next real commit).

- [x] S0 Plan, research, details doc audio section, todo
  - Search online first: done: 4 parallel passes (docs/impl-notes/research-asr-e2e/)
  - user decisions 2026-12-08: reference = the Python model (real time: its streaming algorithm); no draft-verified decoding yet; VoiceDictation macOS only
  - [x] 4 research reports (metrics, front end, streaming, engines)
  - [x] plan docs/impl-notes/qwen3-asr-e2e-plan.md
  - [x] details doc: 'Audio input models' + per-feature cycle / research-at-every-step rules
  - [x] todo.md + perf/todo.json
- [x] S1 Reference artifacts: offline + streaming reference, goldens (~4 h)
  - Search online first: qwen_asr 0.0.6 inference/qwen3_asr.py (init_streaming_state, streaming_transcribe, finish_streaming_transcribe) + cli/demo_streaming.py, vLLM models/qwen3_asr_realtime.py, HF transformers 5.20 models/qwen3_asr (processor: context / language, feature extractor), QwenLM/Qwen3-ASR issue #213 (window mask on sdpa / eager)
  - gate: the streaming port reviewed line by line against qwen_asr's source
  - [x] pin qwen-asr 0.0.6 + transformers 5.20.2 (manifest)
  - [x] check #213: our reference applies the 8 s window mask (and transformers' Qwen3ASR does)
  - [x] models/qwen3_asr/pipeline_reference.py: offline (context, forced / auto language) via reference.py
  - [x] stream_reference(): the official streaming loop line for line on transformers (chunk, re-feed all, prefix minus N tokens, UTF-8 cut rule, finish)
  - [x] goldens tests/data/audio/qwen3_asr/: offline ids per scenario clip + ctx-short / ctx-long / auto-lang; live traces 3 clips x 2 chunk sizes
  - [x] self-check: reference reproduces itself; traces match a second run; manifest
  - done 2026-12-08: pipeline_reference.py + 12 goldens (1.7 MB) + test_audio_reference.py (8 passed); reruns identical; default request == existing s10 golden; tts-dictation golden moved to S7
- [x] S2 Generic audio front end (spec, incremental mel, decoder) (~6 h; took ~4 h)
  - Search online first: HF WhisperFeatureExtractor + Qwen3ASR feature extractor, NeMo FilterbankFeatures, kaldi-native-fbank, llama.cpp mtmd-audio (ideas), ExtAudioFile docs + forum issues, speexdsp / soxr streaming resampler designs
  - gate: mel vs HF <= 3e-5 on every clip + edge lengths
  - [x] include/lokinfer/audio/: AudioSpec JSON schema (log-mel knobs: window, center / pad, power, mel scale + norm, log, Whisper norm; unknown keys fail; fbank / raw later)
  - [x] streaming ResamplerStream push() / finish() (== one-shot bit-exact, 6 rates x 3 push patterns; fixed-order double-accumulated dot)
  - [x] StreamingLogMel: raw log-mel cache of the stable frames + lazy whole-input max clamp (== batch bit-exact after every push, 6 patterns + a late loud click)
  - [x] ExtAudioFile decoder readAudioFile (wav / flac / m4a / mp3, mono + stereo) vs ffmpeg PCM (mp3 LAME delay / padding trim; ffmpeg AAC with -aac_pns 0)
  - [x] features in a shared MTLBuffer (zero copy): moved to S3 (the buffer belongs to the MediaEncoder stage)
  - [x] unit tests (Mac + iPhone): tests/unit/test_audio.cpp (3307 assertions with [speech], green on Mac + iPhone after the aligned fixed-shape GEMM blocks) + tests/python/test_audio_frontend.py (54)
- [x] S3 Pipeline integration: audio segments in lk::text (Mac) (~10 h; took ~2.5 h)
  - Search online first: vLLM multimodal processors (placeholder ranges, PromptUpdate), llama.cpp mtmd chunk API (ideas), HF Qwen3ASR processor + chat template
  - gate: offline goldens ids == reference (near-tie rule); old test_speech_* green unchanged
  - [x] prompt segments (text | media placeholder) + token-count formula before the encoder (chat parts {"type": "audio"} -> one placeholder each, expanded to N_k before any GPU work; N == 0 and rows != N rejected)
  - [x] media encoder stage: the encoder graph over the item (windows inside the graph), rows passed per prefill chunk (splice in-graph), encoder-output cache by content key, media-keyed prefix reuse. Per-window encoding for reuse -> S8; features in a shared MTLBuffer (from S2) -> measure at S10/S12 (front end ~0.1 % of E2E)
  - [x] manifest inputs.audio + inputs.audio_encoder + per-graph inputs; Qwen3-ASR folder = lokinfer-text/1 (export.py + --text-only, C++ ModelStore writes the same manifest + chat_template.jinja)
  - [x] prompt builder: the model's own chat template (rendered == HF, 10/10), context = system message, assistant_prefix for the forced language
  - [x] output post-processor: manifest post_process "qwen3_asr" (src/text/postprocess.cpp; == HF parser + 3000-string fuzz)
  - [x] SpeechToText re-based on lk::text (same API; GPU passes; CPU + old folders keep the own loop; LOKINFER_STT_LEGACY=1 for A/B); test_speech_* green unchanged incl. s1200
  - [x] A/B vs today on clip-2s / 30s / 5min (no regression): ABBA bench_e2e.py s2 109.7-110.5 vs 109.8-109.9 ms, s30 min 935-961 vs 937-952 ms, s300 13.85 vs 13.82 s (+0.2 %); KV capacity 6656 vs 25600 neutral
- [x] S4 lokinfer-transcribe CLI + whole pipeline on iPhone (~6 h; done 2026-12-08)
  - Search online first: whisper.cpp / transcribe.cpp / CrispASR / mlx-audio CLI flags, our lokinfer-decode stats section, our remote GENERATE
  - gate: iPhone ids == reference; no weights held twice
  - [x] tools/lokinfer_transcribe.cpp: positional inputs (any format, - = stdin), --language auto|NAME (SpeechToText: detected language; forced names beyond English on the GPU path), --context / --context-file / --prompt, --format txt|json|verbose_json (OpenAI shape), --stats-json (TTFT / TPOT / stages / RTFx), --timings, exit 0/1/2/130 (^C cancels). `--live` -> S8 (needs the real-time library)
  - [x] speech-to-text kept as the old name for one release (docs/speech-to-text.md)
  - [x] remote GENERATE with audio blobs (feature "text_media"; device stamps features / encoded); local lokinfer-serve: 11/11 (offline + clip goldens, 48 kHz stereo)
  - [x] Python bindings: RemoteDevice.generate(audio=[(pcm, rate, ch)], assistant_prefix, media_cache)
  - [x] CLI tests: tests/python/test_transcribe_cli.py 10/10 (clip + offline goldens, context file / alias, stdin, m4a, stats, errors); test_speech_cli unchanged
  - [x] iPhone offline goldens on device: test_remote_audio.py --device iphone 11/11 (offline + clip goldens, 48 kHz stereo; whole pipeline in LokiHost); deploy unit suite 94/94; no weights twice: pipeline load = GPU +4.1 GB, footprint +3 MB (weights mapped once)
- [x] S5 Correctness breadth + automatic native E2E test (~8 h; done 2026-12-08)
  - Search online first: Open ASR Leaderboard normalizer + eval scripts, vLLM / transformers ASR tests, whisper_streaming / WhisperLive test setups
  - gate: agreement + accuracy gates of today's test, on both devices
  - [x] unit tests: spec, filterbank, resampler (tests/unit/test_audio.cpp, test_audio_frontend.py, S2), N_a on edge lengths + prompt segments + errors (test_text_audio.py edge clips, S3), parsing (test_text_postprocess.py, S3); streaming state machine -> S8 (with the streaming code)
  - [x] small correctness: mel vs HF (S2), cached == recomputed encoder (test_cached_and_uncached_paths_same_ids), short offline goldens + context / auto-lang ids (S1 goldens on Mac, serve and iPhone); live goldens -> S8
  - [x] equivalent paths: split passes == each segment alone (8 s / 12 s), encoder cache hit / off / KV prefix reuse == fresh, pipelined == sync (test_speech_stt); cached vs uncached STREAMING -> S8
  - [x] tests/e2e/qwen_asr native mode (run_all.py): 75 requests (50 TTS, 7 LibriSpeech 2 s - 5 min, 7 edge, 11 context / auto-lang variants; --recordings, --long); run 2026-12-08-s5 PASS: Mac 74 equal + 1 near-tie, iPhone 75/75 equal, WER vs reference 0 on both
  - [x] break-it-on-purpose per gate: compare.py --inject word / ids / empty / missing / language / accuracy each FAIL on the real run (each caught by its own check) + test_qwen_asr_e2e_compare.py (8: clean PASS, 6 faults, missing device)
  - [x] docs/qwen-asr-e2e-test.md rewritten (native + automatic; the user moves it into how-to-full-lokinfer-test.txt step 5: line 17 still says "automatic + manual (human) compare")
- [x] S6 E2E configuration knobs + per-device defaults (~2 h; done 2026-12-08)
  - Search online first: details doc 'E2E Pipeline Configurable', qwen-asr / vLLM option names
  - [x] knobs in the E2E registry: asr.language / context / max_new_base / max_new_per_second / pass_seconds (lossy) / fix_repetitions, media.cache, + ctx.size / decode.pipeline_depth reaching SpeechToText (C++, Python, CLI, file, env). Streaming knobs (chunk s, unfixed chunks / tokens) land with S8 (the guide: add knobs with the feature); encoder window batching: no such lever yet (S10 if one lands)
  - [x] models/qwen3_asr/e2e_options.json (per device ctx.size, _why per value, "_bench_forced": to EOS, no encoder cache, greedy) shipped by export.py and the C++ ModelStore (identical); --mode bench rejects lossy / forced overrides (exit 2)
  - [x] config tests: tests/python/test_transcribe_config.py 17 (10 layer pairs, flag mapping, bench constraints, invalid values, hash, knobs reach SpeechToText, every key documented in docs/text-pipeline.md "Knobs")
- [x] S7 Benchmarking: audio scenarios on e2e.html, all engines (~10 h) — reopened 2026-12-09 09:55 for dictation-growing, DONE 2026-12-09 11:30
  - [x] dictation-growing (user, 2026-12-09: "ok, add dictation-growing yes"): the tts-dictation take re-sent as it grows (2, 4 .. 16 s, 17.6 s), each step a cold request with its own reference (PR.offline); card = median step TTFT / TPOT
    - Search online first: vLLM benchmarks/serve (per-request metrics), NVIDIA Riva / NIM ASR performance (streaming latency split), on-device streaming ASR (arXiv 2604.14493)
    - [x] 2026-12-09 09:50 scenario built (scenarios.py GROWING_SCENARIOS + build_growing; run.py steps; iphone_baselines.py steps as <id>@<s> sub-scenarios merged per rep); quick gate Mac lokinfer: 9 / 9 steps pass, TTFT median 92.2 ms (42.8 .. 123.4), TPOT 9.31 ms
    - [x] record on the Mac: the 5 references (mlx-qwen3-asr, mlx-audio, transcribecpp, llamacpp, mlx-audio-swift), lokinfer paired with each, 2 rounds x 3 (chain started 09:55)
      - 2026-12-09 10:19 pairs 1-3 recorded: mlx-qwen3-asr 107.0 / 12.85, llama.cpp 185.2 / 12.39, transcribe.cpp 180.6 / 13.17, mlx-audio-swift 188.4 / 12.98 ms; lokinfer row now 122.4 / 10.61; mlx-audio pair waits for a quiet Mac (Zoom call); lokinfer row (last pair) 116.9 / 10.28: TTFT LOSER vs mlx (reps 1-2 of a burst drift +70 %: power, diary) -> S10 race
      - 2026-12-09 11:17 mlx-audio pair (quiet Mac): lokinfer 79.0 / 9.13 vs mlx-audio 155.8 / 10.51 -> lokinfer row now #1 on TTFT and TPOT vs every reference; pairs 1-4 overlapped the user's Zoom call -> re-recorded quietly after the S10 race (rerec.sh)
      - 2026-12-09 11:25 quiet re-record of the closest pair (lokinfer + mlx-qwen3-asr; the other 3 lose by > 2x): lokinfer 84.6 ± 12.0 / 9.30 ms vs mlx-qwen3-asr 118.9 ± 25.4 / 13.57, mlx-audio 155.8 / 10.51, transcribe.cpp 180.6 / 13.17, llama.cpp 185.2 / 12.39, mlx-audio-swift 188.4 / 12.98 -> lokinfer #1 on TTFT and TPOT. TTFT shows '?' (spread > 10 %: round medians 90.7 / 78.6, the burst power drift in the diary) but the gap (34 ms) is outside both spreads and our slowest round beats mlx-qwen3-asr's fastest (106.2)
  - [x] 2026-12-09 09:59 Mac reference set cut to 5 (user agreed): transformers (only best on a 0.6 % tie) and CrispASR (never best) off the page, 20 rows removed; analysis in s7-bench.md
    - [x] record on the iPhone: lokinfer, mlx-audio-swift, llamacpp, transcribecpp
      - 2026-12-09 11:29 mlx-audio-swift recorded with the rebuilt app (weights sha256 OK, 2 x 3): 207.7 / 32.79 ms -> iPhone lokinfer 100.0 / 27.61 #1 vs all 3
      - 2026-12-09 11:19 recorded (session 11-04-35, 2 x 3): lokinfer 100.0 / 27.61 ms vs transcribe.cpp 175.6 / 32.67, llama.cpp 216.0 / 31.97 (#1 on both); mlx-audio-swift rejected (no weights hash) -> redo queued with the rebuilt app. Earlier: Fixes on the way: Phone.launch fell through after 3 failed console launches with the app idle (stall), now stop + redo; mlx-audio-swift app sent no weights sha256 -> hashing added, rebuilt + re-recorded after the Mac chain
  - [x] 2026-12-09 09:45 live off the results page (user: "don't put it in E2E Text LLM Results"): live cards + SpeechAnalyzer line removed from e2e.html; 6 live rows moved to perf/e2e-live.json; profiling script bench/e2e/live.py (= run.py --live, records to perf/e2e-live.json); explained in bench/e2e/README.md + docs/speech-to-text.md
  - [x] 2026-12-09 09:58 Final chart removed everywhere (user: "remove it completely"; it was my own addition, = TTFT + TPOT x (n - 1)): e2e.html ranks audio on TTFT / TPOT only, "final" dropped from the 117 result rows and from new rows (raw records keep final_ms); live profile rows keep "finalize"
  - [x] 2026-12-09 details doc: "Testing with a real microphone, system speech APIs and apps" (generic, autonomy rule) + never add unrequested metrics / benchmark sets
  - Search online first: research-asr-e2e/engines.md (transcribe.cpp --batch-jsonl, llama.cpp mtmd perf, CrispASR -v, mlx-qwen3-asr, mlx-audio-swift), NVIDIA AIPerf / vLLM audio bench code
  - gate: every engine verified (same f16 values, same prompt mode, ids) before timing
  - [x] offline scenarios clip-2s .. clip-20min, ctx-short / ctx-long, auto-lang, tts-dictation (bench/e2e/scenarios.py, ids + margins from the S1 / S5 goldens); live-10s / 30s / 2min after S8
  - [x] audio columns on perf/e2e.html: TTFT / TPOT / time to final charts, x label = audio seconds / OSL, tooltip RTFx + stage times (front_end, encoder, prefill); validation accepts kind "audio" rows (node check 2026-12-08). Still open: WER, memory, live columns (S8)
  - [x] worker protocol: audio "ids" / "run" requests (PCM blob, stage stamps); live push schedule after S8
  - [x] transformers MPS f16 adapter (transformers_asr_worker.py): smoke 2026-12-08 19:02, ids gates pass; lokinfer ahead on all 4 scenarios (clip-10s TTFT 80 vs 158 ms, final 278 vs 467 ms)
  - [x] llama.cpp mtmd adapter (b13039 in-process, worker.cpp + libmtmd, F16 GGUF + F16 mmproj): ids gates pass on 5 scenarios; smoke 2026-12-08 19:12 (build running alongside: correctness only): lokinfer ahead everywhere (clip-2s final 115 vs 161 ms, tts-dictation 726 vs 974 ms)
  - [x] transcribe.cpp adapter (fcdf11c + lk-trace patch: prompt ids, sampled ids + stamps; F16 GGUF, C API in-process): gates pass on 5 scenarios incl. tts-dictation 17.6 s (full-attention encoder within the near-tie rule); smoke: lokinfer ahead everywhere (clip-10s final 285 vs 411 ms)
  - [x] mlx-qwen3-asr adapter (0.4.4, fp16 from the original checkpoint, the library's offline steps with stamps): gates pass on 5 scenarios; smoke: closest TTFT competitor so far (clip-2s 50.6 vs 37.1 ms), lokinfer ahead everywhere
  - [x] mlx-audio-swift Mac adapter (harness --worker mode, E2EWorker.swift = generateSingleChunk's steps with stamps): gates pass on 5 scenarios; smoke finals 196 / 456 / 478 / 1054 ms (clip-2s / clip-10s / ctx-short / tts-dictation)
  - [x] lokinfer iPhone audio rows (run.py --device iphone-gpu, GENERATE with the PCM blob): gates pass; smoke TTFT / TPOT / final clip-10s 87 / 27.3 / 690 ms, tts-dictation 125 / 28.4 / 1930 ms
  - [x] iPhone mlx-audio-swift (harness --asr-e2e plan mode; iphone_baselines.py audio support: plan audio, PCM copy, audio gates / metrics shared with run.py): quick 2026-12-08 19:21, ids + gates pass; lokinfer ahead on all 5 (TTFT clip-10s 90 vs 213 ms, TPOT 27.3 vs 32.3 ms, tts-dictation final 1920 vs 2385 ms)
  - [x] mlx-audio (Python) Mac adapter (0.6.4, generate_step mirror on the inner _model): gates pass on 4 scenarios; ctx-short rejected by the ids gate by design (its system turn is "{ctx}\n", first diff at 78); smoke 2026-12-08 19:25: lokinfer ahead on all 4 (clip-10s final 285 vs 392 ms, TPOT 8.5 vs 10.8 ms)
  - [x] CrispASR Mac adapter (main 3846f0d + ggml / c2pa-audio submodules at the pinned commits; static qwen3_asr target, Metal; worker = the CLI's transcribe_once greedy sequence over the public C API, unpatched; knob windowed_attn): gates pass on 5 scenarios (full-attention encoder default); smoke 2026-12-08 19:31: slowest engine so far, TPOT 17-27 ms (full-vocab F32 logits to the host every step), finals 210 / 617 / 719 / 1897 ms (lokinfer 115 / 285 / 316 / 726)
  - [x] memory column: bench/e2e/footprint.py samples the worker tree's phys_footprint + resident size every 100 ms from the orchestrator (proc_pid_rusage V4, incl. GPU memory on Apple silicon: WWDC22 10106; 100 ms = openquack's whisper bench), per timed run -> rows peak_footprint_mb / peak_resident_mb, e2e.html tooltip; tests/python/test_e2e_footprint.py 4. First readings clip-30s: lokinfer 132 MB footprint (weights mapped from the file: clean pages, resident only), CrispASR 5.1 GB, transcribe.cpp 0.63 GB
  - [x] long-clip gates: CrispASR full attention fails from clip-30s (diff at 48, margin 0.21) -> knob windowed_attn (reference 8 s windows) default on Mac: passes clip-2s .. clip-2min (TPOT grows to 101 ms at clip-2min: clip-20min > 15 min / run, not run); transcribe.cpp (full attention, no window option) fails from clip-30s: recorded on the <= 17.6 s scenarios only
  - [x] iPhone mlx-audio-swift long clips: SIGKILL (no jetsam report) at the first clip-2min run; Mac footprint 7.9 GB (MLX cache up to the memory limit) -> knob cache_mb 512 (upstream VoicesApp value): 5.2 GB, same speed; iPhone record 2026-12-08T19-52-04 (2 x 3, 747 s): 20 rows, all gates pass, lokinfer #1 on 10 / 10 (TTFT 1.4-2.5x, TPOT 1.16-1.22x; clip-5min TTFT 2015 vs 3742 ms, TPOT 33.3 vs 40.8 ms)
  - [x] Core AI: no f16 Qwen3-ASR export exists -> no row (s7-bench.md)
  - [x] iPhone adapters: llama.cpp xcframework, transcribe.cpp / CrispASR (if they run)
    - [x] decided 21:55 (research: transcribe.cpp bindings/swift Package.swift = macOS 13+ / iOS 16+ via its scripts/ci/build_xcframework.sh xcframework, release v0.3.0 ships TranscribeCpp.xcframework; CrispASR: no iOS build in its repo, only a Dart wrapper claims iOS): transcribe.cpp gets an iPhone harness (same scenarios as its Mac rows: <= 17.6 s, full-attention encoder); CrispASR stays Mac-only (no supported iOS path; slowest Mac engine)
    - [x] transcribe.cpp iPhone: build + gate + record after the Mac chain (<= 17.6 s scenarios)
      - [x] recorded 2026-12-09T00-21-00 (2 x 3, weights sha256 OK): lokinfer #1 on TTFT / TPOT / final 7 / 7 each (closest: clip-5s TTFT 94 vs 105 ms; TPOT 24.9-28.4 vs 32.6-33.9 ms). Fixes on the way: the app sent no weights hash (assertion 6 skipped silently) -> app hashes its GGUF + the bench rejects a baseline without a hash; cold console launches 10002 x 3 aborted the first record -> plain-launch kick + retry in Phone.launch
      - [x] 2026-12-08 23:55 built (static iOS, Metal embedded, force_load); GGUF 4.1 GB copied (symlink resolved); --quick gate: ids OK 7 / 7; record 2 x 3 started 23:55
      - [x] written 21:57: <baselines>/transcribecpp-e2e-ios (core/e2e_transcribe.cpp = the Mac worker's transcribe_run request in the llamacpp-e2e-ios plan protocol: ids gate from lk_trace, warm-up, timed runs, mel / encode stages), build_transcribe_ios.sh (its build_xcframework.sh iOS flags, static, Metal embedded), gen_project.sh (-force_load every archive, as its own script), iphone_baselines.py APPS entry + engine_version, GGUF linked under <baselines>/models
    - [x] llama.cpp: harness core/e2e_llama.cpp audio plan path written (= the Mac worker's mtmd path; research: llama.cpp PR 21935 LLAMA_BUILD_MTMD for Apple static builds), build_llama_ios.sh + project with libmtmd / vendor-hash, iphone_baselines.py model entry (F16 GGUF + mmproj), knob n_ctx 6656; iOS build + gate run after the Mac records (quiet Mac)
      - [x] 2026-12-08 23:44 built (b13039 e07f2c6c, LLAMA_BUILD_MTMD, Metal embedded); gate fix: the app hashed only the LM GGUF, the Mac expects LM + mmproj (dict keyed by the plan's file names) -> app hashes both; --quick gate: sha OK, ids OK on 10 / 10
      - [x] recorded 2026-12-08T23-10-42: lokinfer #1 on TTFT / TPOT / final 10 / 10 each (caveat: thermal serious in round 2 inflated llama.cpp's round-2 TPOT ~32 -> ~38 ms; round 1 alone still lokinfer: e.g. clip-2s TPOT 25 vs 29). (started 23:10; LokiHost SIGTERM at 23:29 after thermal serious, redeployed 23:43; bench hardened: 20 s TCP handshake timeout, host redeploy on connect failure)
  - [x] Apple SpeechAnalyzer live rows (information only)
    - [x] 2026-12-09 09:13 recorded (perf/e2e-live-info.json, served; no permission prompt appeared): first result ~4.0 s on every scenario (SpeechAnalyzer's volatile results start after ~4 s of audio); finalize live-10s 124-215 ms, live-30s 387-433 ms, live-2min 91-109 ms; WER vs the reference 0 / 0.030 / 0.038. lokinfer live (02-22-44): update p50 156 / 187 / 279 ms, finalize 190 / 188 / 402 ms
    - [x] 2026-12-09 01:44 tool built (swift build -c release, 7.5 s); run WAITS FOR THE USER'S OK: SpeechAnalyzer may show a Speech Recognition permission prompt (standing rule: no permission-prompting tools unasked)
  - S7 final status 2026-12-09 11:30 (perf/e2e-results.json, page rule): Qwen3-ASR lokinfer #1 on 44 / 46 cells (iPhone all; Mac all but 2 TTFT cells vs mlx-qwen3-asr: clip-30s 271.5 vs 248.2 ms, tts-dictation 177.6 vs 173.1 ms = the S10 prefill-energy lead); dictation-growing #1 on TTFT + TPOT on both devices
  - S7 status 2026-12-09 01:44 (perf/e2e-results.json, e2e.html rule): Qwen3-ASR #1 19 / 21 (iPhone 10 / 10; Mac 9 / 11: TTFT losses vs mlx-qwen3-asr clip-30s 271.5 vs 248.2 ms, tts-dictation 177.6 vs 173.1 ms -> S10 per-request-cost lead); page total 31 / 33
    - [x] 21:47: tool written (<baselines>/speechanalyzer-live, SwiftPM, not built: quiet Mac): raw 16 kHz clip pushed in 100 ms blocks at 1x into SpeechAnalyzer + SpeechTranscriber (volatile results), untimed asset install / prepareToAnalyze / format conversion, JSON line per result + done (first result, finals, end-of-audio). API checked against the macOS SDK Speech.swiftinterface (start(inputSequence:), finalizeAndFinishThroughEndOfInput, Result.isFinal)
    - [x] 21:47: runner bench/e2e/speechanalyzer_live.py (live scenarios x 3 runs: first result, finalize, results, WER of the finals vs the reference; perf/e2e-live-info.json); page line added to perf/e2e.html live cards (Mac, "for information", optional file; JS parse-checked); run after the live records
  - [x] component benches: front end, resampler, detokenizer
    - [x] research (agent: HF / whisper.cpp / knf / MLX mel, soxr / resampy / torchaudio, DecodeStream / vLLM; research-asr-e2e/s7-components.md) + bench/components/asr_frontend.py (--check: all mel / resampler / detok rows pass their equality checks, 2026-12-08)
    - [x] timed run after the Mac records (single thread + P-core rows); streaming-mel timing binding; whisper.cpp / knf rows
      - [x] 2026-12-09 00:57 single-thread timed run DONE 01:30, 103 rows (detok #1 4 / 4 ~11x; log-mel #1 30 s+ 1.4-1.8x, loses clip-2s 0.76 vs 0.31 ms; resampler loses 44.1 kHz to torchaudio.Resample, wins 48 kHz kaiser_best tier; both losers -> S10 leads; 20 min references not run: linear, > 1 h) (restarted 00:57 after shrinking the 20 min reference rows to 1 warm + 1 timed call: the full policy was ~1 h); then P-core rows
      - [x] 2026-12-09 03:38 bench fix: the log_mel / log_mel_stream_run bindings rebuilt the MelExtractor tables (DFT basis in f64) + parsed the spec JSON on every call, while the pipeline builds them once at load and torchaudio's module keeps its tables: now cached per spec string (python/ext/speech.cpp). 1 thread: 20 ms 0.65 -> 0.053 ms, 2 s 0.74 -> 0.157 ms (torch.stft 0.31), 30 s 2.36 -> 1.75 ms. Merge fix: --only replaces only its components' rows (it dropped the whole run). Mel rows re-measured (2026-12-09 03:45): 1 thread #1 at every length (2 s 0.158 vs 0.304, 20 min 79.6 vs 144.0); 8 threads #1 at 2 s / 30 s, LOSS 5 min 19.5 vs 16.7 and 20 min 79.7 vs 63.7 (ours single-threaded -> S10); resample / detok rows kept
      - [x] 2026-12-09 03:47 same artifact in the resampler rows: the resample / resample_stream bindings built the kaiser filter per call (44.1 kHz: 2.7 ms of the 2 s row's 4.56 ms; the pipeline caches it per rate): cached per (from, to). 44.1k 2 s 4.56 -> 2.0 ms (still a real loss to torchaudio.Resample 0.25 -> S10). Re-measured (2026-12-09 04:07): 48 kHz #1 at every length on 1 + 8 threads; 44.1 kHz LOSS at 2 s (1.91 vs 0.25 ms) and 30 s (7.2 vs 4.1) on 1 thread, + 5 min on 8 threads (62.3 vs 20.9) -> S10 (sgemm prototype 0.052 ms at 2 s)
      - [x] caveat resolved (row 'lokinfer-1-thread' = the stream resampler with one push, checked equal; 'lokinfer' labeled all cores): the batch 'lokinfer' resample row splits 16k-output blocks across cores (Resampler::process), so it is not single-thread like the others: add a 1-thread knob or label the row
      - [x] streaming-mel timing binding staged 21:49 (patch: C.audio.log_mel_stream_run = 100 ms pushes + features() every 2 s, no batch compare; asr_frontend row lokinfer-stream-100ms checked vs hf-numpy like the others; anchors dry-run OK)
      - [x] 2026-12-08 23:44 --check 107 rows: 2 rejects were the check's own length rule (torchaudio computes ceil(new*n/orig) in float32: clip-5min@44100 4802537 vs the exact 4802538 = librosa's rule, ours); check now expects the exact float64 ceil -> 0 rejected
  - [x] first full record both devices (2026-12-08 ~21:45: Mac chain lokinfer + {llamacpp, mlx-qwen3-asr, mlx-audio, mlx-audio-swift, transformers, transcribecpp, crispasr}, 2 rounds x 3 each; iPhone lokinfer + mlx-audio-swift; clip-20min not on the phone: ctx 6656)
    - [x] iPhone: recorded 19-52-04, lokinfer #1 on 10 / 10
    - [x] Mac lokinfer + llama.cpp recorded 20:15: lokinfer #1 on 11 / 11, but round 1 disturbed by my CPU checks (lokinfer spreads up to +-6 ms TPOT; ctx-long 667 +- 320 vs 674 ms) -> quiet re-record queued after the chain
    - [x] Mac mlx-qwen3-asr recorded 2026-12-08T20-54-37 (2 x 3): lokinfer #1 on TPOT 11 / 11 and final 11 / 11, but TTFT only 6 / 11: loses clip-30s 301.8 vs 248.2 ms, tts-dictation 216.2 vs 173.1, clip-2min 853.6 vs 840.2, ctx-long 556.8 vs 554.2 (tie), ctx-short 164.6 vs 165.9 (tie, +-63). Stages: prefill is the gap (clip-30s 216 vs 175 ms at ~400 rows, tts-dictation 151 vs 120 at ~250 rows), encoder second (clip-30s 79.5 vs 67.4) -> S10 leads below
    - [x] Mac mlx-audio recorded 2026-12-08T21-13-16 (9 comparable cards; ctx-short / ctx-long rejected by the ids gate, mlx-audio renders its own prompt): lokinfer #1 final 9 / 9 (clip-20min 85.1 vs 93.8 s), TTFT 9 / 9 (clip-30s thin: 308 vs 314 ms, +-9), TPOT 8 / 9 + clip-5min tie (12.86 vs 12.87 ms)
    - [x] Mac mlx-audio-swift recorded 2026-12-08T21-30-41: lokinfer #1 on TTFT / TPOT / final 11 / 11 each (clip-30s TTFT thinnest: 311 vs 329 ms; clip-20min final 82.2 vs 97.1 s)
    - [x] Mac transformers (MPS f16) recorded 2026-12-08T21-47-48: lokinfer #1 on TTFT / TPOT / final 11 / 11 each (closest: clip-2min TTFT 829 vs 1014 ms; clip-20min final 81.5 vs 149.7 s)
    - [x] Mac transcribe.cpp recorded 2026-12-08T22-07-14 (7 scenarios <= 17.6 s): lokinfer #1 on TTFT / TPOT / final 7 / 7 each (closest: clip-2s TTFT 39.6 vs 59.5 ms)
    - [x] Mac CrispASR recorded 2026-12-08T22-14-24 (no clip-20min; ctx-long rejected by the ids gate: 1169 vs 1167 tokens, first diff at 10): lokinfer #1 on TTFT / TPOT / final 9 / 9 each (closest: clip-2s TTFT 41.3 vs 79.6 ms; clip-5min final 13.4 vs 218.7 s)
    - [x] Mac llama.cpp re-recorded 2026-12-08T22-34-56 (all 11 scenarios incl. clip-20min): lokinfer #1 on TTFT / TPOT / final 11 / 11 each (closest: TPOT clip-20min 17.6 vs 19.8 ms; tts-dictation TTFT 178 vs 297 ms)
    - [x] Mac mlx-qwen3-asr (restarted ~20:50 after the disk incident: 216 MiB free, swap full; 41 GB of quantized Llama caches deleted, user-approved), mlx-audio, mlx-audio-swift, transformers, transcribecpp (<= 17.6 s scenarios), crispasr (no clip-20min), then the llama.cpp re-record (~2 h total)
- [x] S8 Real-time STT: reference algorithm, then exact reuse (~12 h)
  - Search online first: research-asr-e2e/streaming.md + per lever: NeMo cache-aware encoder, Voxtral realtime, vLLM realtime anchor requests (PR 28973), prefix-cache invalidation, Apple SpeechAnalyzer API
  - gate: every update == reference trace on Mac + iPhone; every live-2min update < chunk duration
  - [x] StreamingTranscriber API (push / final + volatile / finish / cancel)
    - [x] 2026-12-09 02:22 built + tested: test_speech_streaming 14 / 14 (--run-slow), C API test_capi_stt (Mac + iPhone), remote STT_STREAM 7 / 7
    - [x] written 2026-12-08 20:58 (code only; build + tests after the Mac record chain, quiet Mac): include/lokinfer/speech/speech_to_text.h StreamOptions / StreamUpdate / StreamingTranscriber (any rate / channels via ResamplerStream; stable + volatile text split; cancel via StreamOptions::cancel), TranscribeOptions::assistantPrefix, Pass::raw / promptIds, SpeechToText::transcribePass (one pass, no split) + tokenizer(); src/speech/streaming.cpp; Python binding speech.StreamingTranscriber / transcribe_pass. Research: no other port of the rollback scheme exists; vLLM's Qwen3ASRRealtimeBuffer (segment 5 s) is a different (segmenting) scheme (research-asr-e2e/streaming.md)
  - [x] the reference algorithm (uncached) == S1 traces
    - [x] tests/python/test_speech_streaming.py written: 8 st_* goldens (prefix + prompt ids + tokens / near-tie + raw + text per update), push sizes don't matter, 48 kHz input, misuse
    - [x] run on Mac (after the records), then iPhone
      - [x] 2026-12-09 01:48 iPhone (remote STT_STREAM, LokiHost redeployed): tests/python/test_remote_stt_stream.py --run-slow 7 / 7 (every st_* trace == golden per update on the device; live-2min paced at 1x: every update < 2 s)
      - [x] 2026-12-08 22:59 Mac: 14 / 14 pass with --run-slow (all 8 st_* traces == golden per update); test_window_reuse_long fixed: a mel-clamp raise (s111 update 43) re-encodes all 11 windows by design, the KV-reuse assert now exempts it
  - [x] lever research: encoder windows independent at 8 s (104 tokens) except the mel's global-max clamp (invalidation check), LM causal prefix reuse (s8-streaming.md "Levers")
  - [x] lever: incremental mel
    - [x] 2026-12-09 02:22 iPhone A/B (STT_STREAM, 1x): neutral (live-2min p50 510 vs 511 ms, finalize 683 vs 686) -> kept on
    - [x] 2026-12-09 02:09 Mac A/B (live, 1x, --lk-settings stream.incremental_mel=0): neutral (live-2min p50 279 vs 276 ms, finalize 384 vs 405; mel is ~2.4 ms per 30 s) -> kept on (exact, cheaper for long takes)
    - [x] written: StreamOptions::incrementalMel (default on) feeds audio::StreamingLogMel (S2, bit-identical) -> transcribeFeatures; A/B test (on == off, exact)
  - [x] lever: encoder window cache (+ clamp invalidation)
    - [x] 2026-12-09 02:22 iPhone A/B (window_reuse=0): live-2min p50 760 -> 511 ms, p90 1157 -> 657, finalize 1282 -> 686; live-30s p50 443 -> 381 -> kept on
    - [x] 2026-12-09 02:09 Mac A/B (stream.window_reuse=0 turns off window cache + KV prefix reuse + tail-only prefill together): live-2min p50 551 -> 276 ms, max 1013 -> 821, finalize 1018 -> 405; live-30s p50 232 -> 188 -> kept on
    - [x] written: StreamOptions::windowReuse -> SpeechToText::transcribeWindows: one media item per 8 s encoder window (prompt with one placeholder per window = the same expanded ids), keys = (stream, window, mel max) for finished windows / data hash for the open one, so a raised mel clamp re-keys every window (invalidation by construction); pipeline encoder cache now LRU by bytes (256 MB) instead of FIFO 4 items (a stream hits every finished window each update), GenerateStats::cachedMedia
  - [x] lever: KV prefix reuse (prompt head + finished windows)
    - [x] 2026-12-09 02:22 measured inside the window_reuse arm (Mac + iPhone A/B above; correctness: levers on vs off + st_s111 long reuse tests)
    - [x] written: same path, keepCache = true: the pipeline's LCP over (id, media key) per position keeps the head + finished windows' KV
  - [x] lever: tail-only prefill
    - [x] 2026-12-09 02:22 measured inside the window_reuse arm (Mac + iPhone A/B above)
    - [x] written: falls out of the LCP (prefill from the first changed window); tests: levers off vs on (near-tie), st_s111_2s long reuse (<= 2 windows encoded, > 100 cached positions per late update)
  - [x] lever: pipelined decode
    - [x] 2026-12-09 02:22 iPhone A/B (pipeline_depth=1 vs 0): neutral (live-2min p50 510 vs 511, finalize 683 vs 686) -> iPhone default 0 kept
    - [x] 2026-12-09 02:09 Mac A/B (pipeline_depth=1 vs 0): neutral (live-2min p50 284 vs 276 ms, finalize 400 vs 405) -> Mac default 0 kept
    - [x] research 21:27 (s8-streaming.md): no code, P5 = load knob decode.pipeline_depth; A/B --pipeline-depth 0 / 1 on live-10s / 30s / 2min Mac + iPhone; expect a few ms per update (P5: -1.8..-4.9 % after idle)
  - [x] lokinfer-transcribe --live (file at 1x, stdin, mic)
    - [x] 2026-12-09 02:22 built; test_transcribe_cli --live tests pass (unpaced == S1 trace, paced 4x, stdin stream, options, verbose_json refused)
    - [x] written 2026-12-08 21:05 (build after the records): --live / --live-speed (files paced in 100 ms blocks; --raw-f32 - = stdin as it arrives), knobs asr.stream_chunk_s / _unfixed_chunks / _unfixed_tokens (--chunk-s / --unfixed-chunks / --unfixed-tokens, docs/text-pipeline.md table), tty line with the revisable part dimmed, --format json = JSON line per update, stats update mean / max + lag; tests in test_transcribe_cli.py (S1 trace texts 2 s / 1 s, paced 4x, stdin). Research: whisper-stream --step / --length, dg listen -, qwen-asr-cli --stdin, pv -L pacing (s8-streaming.md)
    - [x] mic input (macOS AVAudioEngine; shares the S9 app's recorder)
      - [x] 2026-12-09 02:22 --mic built (tap API updated for macOS 27: installTapOnBus:...error:block:), Info.plist embedded (otool __TEXT,__info_plist OK); a real --mic run waits for the user (microphone prompt / audio)
      - [x] 2026-12-09 09:16 real --mic run (tts-dictation.wav played on the MacBook speakers, built-in mic): BUG found + fixed: AVAudioEngine stops on a configuration change (playback starting on the output device) and the take silently stopped receiving audio (2.3 s captured of ~20 s); mic_capture.mm now observes AVAudioEngineConfigurationChangeNotification, re-taps and restarts. After: 21.3 s captured, 11 updates (mean 220 / max 664 ms: the restart spike), final text 147 ms after the end of the audio; the text matches the clip except the first sentence (audio lost during the restart at playback start)
      - [x] tools/mic_capture.{h,mm} written: input-node tap in the hardware format (a tap can't resample: Apple forums 768684 / 88144), mono float32 queue; the stream's resampler does 16 kHz. CLI wiring after ALLDONE
      - [x] --mic wiring staged 21:38 (patch script, applied after ALLDONE): --mic implies --live, first ^C ends the take and finalizes, second leaves; tools/lokinfer_transcribe-Info.plist embedded via -sectcreate __TEXT __info_plist (NSMicrophoneUsageDescription; TCC asks through the terminal = responsible process). Research: Apple forums 771601 / 678838, steipete's CLI TCC guide, mjtsai 'responsible process'
  - [x] live bench scenarios live-10s / live-30s / live-2min (plan "E2E scenarios": push at 1x, per-update gates, update p50 / p90 / max, real-time margin, finalization latency)
    - [x] scenario records (bench/e2e/scenarios.py build_live: S1 traces per update) + perf/e2e.html "(live)" cards (Update p50 / Finalize charts, tooltip p90 / max / margin / lag)
    - [x] run.py live_block + live_problems / live_metrics, lokinfer worker "live" cmd, SpeechToText.load(text_model=) binding: staged as a patch (the record chain imports these files), apply after ALLDONE
    - [x] 2026-12-08 23:55 applied + built; live records built (6 / 15 / 56 updates); Mac smoke (quick, not recorded): update p50 159 / 187 / 280 ms, max 189 / 246 / 825 ms (< 2 s chunk), finalize 191 / 187 / 400 ms; fixed run.py summary print (no RTFx on live rows)
    - [x] Mac live record (quiet Mac) -> e2e.html live cards: 2026-12-09T02-22-44 (2 x 3): update p50 155.5 / 187.1 / 279.1 ms, finalize 190 / 188 / 402 ms (live-10s / 30s / 2min); every update gated == S1 trace
    - [x] iPhone live record 2026-12-09T02-35-02 (2 x 3, gated): update p50 364 / 382 / 512 ms, finalize 492 / 358 / 692 ms; run.py --device iphone-gpu live cmd added (DeviceLokinfer -> STT_STREAM, device timings); quick live-10s OK (p50 365 ms); record 2 x 3 started 2026-12-09 02:35
  - [x] iPhone: remote streaming messages, traces on device
    - [x] written: remote STT_STREAM (28, feature "stt_stream": a paced stream on the device on the loaded pipeline's TextModel, every update with device timings), RemoteDevice.stt_stream(); speech::LoadOptions::textModel; lokinfer_remote links lokinfer_speech
    - [x] deploy + traces on the iPhone (after the Mac records; phone lock): 2026-12-09 01:48 7 / 7 incl. the live-2min gate
      - [x] tests/python/test_remote_stt_stream.py written 21:23 (--device iphone / serve): every S1 trace per update (prefix, prompt ids, tokens near-tie, text) + @slow live-2min paced 1x gate (max update < 2 s)
- [x] S9 VoiceDictation app in lokinfer (macOS) (~10 h) — DONE 2026-12-09 11:43, user-confirmed
  - Search online first: Swift 6.2 C++ interop with CMake static libs, AVAudioEngine tap latency / RemoteIO, KeyboardShortcuts issues, the original app's spec + gotchas
  - [x] apps/voice-dictation/ SwiftPM (macOS 26), Core (Take, TakeStore, TranscriptAssembler) + tests
    - [x] 2026-12-09 02:52 built (target macOS 27 = the static libs'); swift test 10 / 10
  - [x] app: state machine, recorder, panel, paste, player, hotkeys, menu, shortcut window, self-test (same behavior)
    - [x] 2026-12-09 02:52 builds under Swift 6 (fixes: SessionController stream type AnalyzerInput -> AVAudioPCMBuffer, @preconcurrency AVFoundation: one owner per buffer); behavior = the user test. Open: 2 macOS 27 deprecations in AudioRecorder (audioUnit -> withAudioUnit, block installTap -> error variant), left until researched (the recorder carries a real-hang workaround)
    - [x] 2026-12-09 02:56 SDK 27.2 headers read: input-device selection moved to withAudioUnit (lends the unit for the call); the error-variant tap reaches Swift only as __installTap with the error parameter imported as `()` (NS_REFINED_FOR_SWIFT, no overlay yet), so the block tap stays (1 warning, commented). Rebuilt + reinstalled signed; tests 10 / 10; self-test tts-dictation 207 ms stop -> text (same). The device-selection path runs only with the mic: covered by the user test
  - [x] Transcriber on StreamingTranscriber; model preload; finalize timeout
    - [x] 2026-12-09 02:52 headless self-test (--self-test-file <audio>: the take path at 1x without mic / UI) gives the S1 text; model load 0.47-0.51 s warm, 3.6 s cold
    - [x] written 2026-12-08 (not built): C API include/lokinfer/c/stt.h + src/capi/stt_c.cpp (load / transcribe / stream new-push-finish-latest-cancel / set_metallib); app copied to apps/voice-dictation as LokiDictation (org.lokinfer.LokiDictation, SAME hotkeys ⌃⌥T / Esc per the user; the standalone app deactivated), Transcriber.swift on the C API (one serial queue, 5 s finalize cap), Speech framework + permission removed, CLokinfer SwiftPM target linking build/lokinfer/liblokinfer_all.a; research: SwiftPM C target + unsafeFlags -L/-l for a prebuilt static lib (Swift forums), C API over C++ interop (robust across toolchains)
  - [x] build script (generic bundle id, signing identity from env)
    - [x] 2026-12-09 02:52 fixed: the archive search picked build/ios-xcode's iOS liblokinfer_capi.a (link error 'built for iOS'): $BUILD/lib<name>.a first, iOS / wheel trees excluded
    - [x] written: scripts/build.sh (cmake lokinfer_capi, libtool merge, metallib in Resources, SIGN_IDENTITY env, ad-hoc default)
  - [x] docs/voice-dictation.md (written; finalize after the user test)
  - [x] stop -> paste latency measured
    - [x] 2026-12-09 02:52 --self-test-file, Mac, 1x: stop -> final text 195 ms (10 s take), 210 ms (17.6 s), 433 ms (2 min); the paste (Cmd-V event) adds a few ms
  - [x] user confirms on the real machine
    - [x] 2026-12-09 11:43 CONFIRMED by the user ("I'm talking to you using the voice detection app, so I guess it's working now"): takes pasted into VS Code. First takes 11:41-11:42 left the text on the clipboard: Accessibility granted while the app ran, the process kept the old event-posting state; relaunch fixed it (documented in docs/voice-dictation.md + details doc)
    - [x] 2026-12-09 09:40 self-driven attempt: app launched from ~/Applications (menu-bar item visible, model loaded 472 ms, hotkey ⌃⌥T registered); synthetic ⌃⌥T via System Events refused ('osascript is not allowed to send keystrokes', 1002): the real take needs the user's key press or a one-time Accessibility grant for the terminal
    - [x] 2026-12-09 02:54 installed signed to ~/Applications/LokiDictation.app (same signing identity as the old app; new bundle id -> macOS asks Microphone + Accessibility once more); not launched, waiting for the user
- [x] S10 L1 kernels at every E2E shape (offline + live) — closed by the user 2026-12-12 (Mac 792 / 792, iPhone 765 / 775)
  - Search online first: kernel diaries' source lists + per kernel: llama.cpp ggml-metal, MLX steel / sdpa, transcribe.cpp encoder (measured only, never included)
  - [x] 2026-12-09 09:08 resampler GEMM path (started: user said start S10 now, the S9 user test whenever it comes)
    - [x] 2026-12-09 11:54 recorded (perf/asr-components.json, 1 + 8 threads): resampler #1 on every row; 44.1k 1 thread 2 s 0.118 vs torchaudio.Resample 0.253 ms, 30 s 0.74 vs 3.93, 5 min 7.07 vs 93.7; 8 threads 5 min 7.2 vs 19.7
    - Search online first: done (docs/impl-notes/research-asr-e2e/s10-frontend.md: torchaudio conv1d -> GEMM, speexdsp / FFmpeg polyphase) + scratch prototype
    - [x] built: Resampler GEMM path for new >= 16 (dense [chunks * orig, new] kernel, fixed 16-period blocks aligned to absolute periods, chunks in-place strided sgemms; same block code in process and ResamplerStream) + NEON f32 polyphase dot for the rest; 1 thread 44.1k 2 s 1.91 -> 0.10 ms (torchaudio.Resample 0.25), 30 s 7.2 -> 0.73 ms; 48k 2 s 2.0 -> 0.43 ms
    - [x] stream == batch bit-exact (unit [audio], 3264 assertions, 5 rates x 4 push patterns); unit suite 739806 assertions pass; parity tolerance 1e-6 x peak vs the f64 reference (ours <= 5.8e-7, torchaudio's own f32 4.4e-7 .. 2.3e-5)
    - [x] 2026-12-09 09:26 full Python suite 575 passed; unit suite 739818 assertions; iPhone [audio] 3264 assertions, 0 failures (fixed 16-period blocks hold under the iPhone sgemm); committed with the threaded mel. Component rows: re-measured together with the mel rows (one quiet pass)
  - research only while S9 waits for the user (2026-12-09 03:13): agent on resampler 44.1 kHz + log-mel short clips / threads (torchaudio sinc kernel, speexdsp polyphase, soxr, vDSP n=400, whisper.cpp mel) -> docs/impl-notes/research-asr-e2e/s10-frontend.md; no code until S9 is confirmed
    - [x] 2026-12-09 03:18 research done (s10-frontend.md). Resampler: torch = 441/160 polyphase as one AMX GEMM ([160,1,815] conv1d stride 441, ~100 G MAC/s); ours does 2.2x fewer MACs but scalar f64 + div/mod per output (~2.5 G MAC/s). Experiments: (1) packed NEON f32 polyphase with an integer phase step, (2) 2 x sgemm in-place strided (no im2col), (3) smaller thread blocks. Log-mel: our DFT-as-GEMM is 160 k MAC/frame vs pocketfft ~9 k; vDSP rejects n = 400 (bin-exact padding impossible). Experiments: (1) own mixed-radix 400-point real FFT, 4 frames per NEON vector, (2) sparse Slaney mel (2 nonzeros/bin) + fused small blocks, (3) frame-aligned dispatch_apply threading (bit-exact)
    - [x] 2026-12-09 03:34 scratch prototype (outside lokinfer, same kaiser_best filter, 1 thread, median of >= 30 runs): 44.1k -> 16k 2 s: current loop 3.47 ms, NEON f32 polyphase 0.90 ms (x3.9, maxdiff 4.5e-8), 2 strided in-place cblas_sgemm (K split in chunks of orig = 441, lda = orig, no im2col) 0.052 ms (x66; torchaudio 0.25 ms), 30 s 52.3 -> 0.41 ms, maxdiff 2.4e-7. 48k -> 16k (new = 1: GEMV) sgemm 2.39 ms -> keep NEON f32 there (0.75 vs 3.74 ms). Open before integrating: stream == offline bit-exactness (GEMM sum order vs block size; process whole periods in fixed-size blocks), parity tests vs torchaudio with f32 sums
    - [x] 2026-12-09 05:41 scratch bit-stability check (Mac, 30 s, 44.1k): blocks of 2..1000 periods give the same bits as one call; a 1-period block (M = 1: Accelerate's GEMV path) differs on 41 % of outputs. The iPhone sgemm differs by M (mel note), so the integration uses fixed-size period blocks aligned to absolute period indices (zero rows past the end), like the mel extractor's 64-row blocks
  - [x] (superseded: S10 / S11 closed by the user 2026-12-12) lead from the S7 Mac record (2026-12-08): clip-20min TPOT lokinfer 23.1 ms vs llama.cpp 20.5 ms (TTFT 14.9 vs 22.3 s); our TPOT grows 8.5 -> 23 ms from C ~ 60 to ~ 19k, but the decode attention diary puts attention at 204 us x 28 layers = 5.7 ms at C = 15600: ~ 9 ms of growth is outside the attention kernel (something O(context) per step: profile decode at C = 19k with prof-lokinfer first; then llama.cpp's flash_attn_ext_vec nwg = 32 long-KV structure)
    - [x] targeted pass 21:28: llama.cpp Metal vec FA = KV split over nwg = 32 workgroups (partial softmax) + kernel_flash_attn_ext_vec_reduce (log-sum-exp merge); CPU split-KV PR 19209 kicks in at >= 512 KV, Vulkan 14554 spreads split_k_reduce; sparse vec_idx (28098) compacts finite mask entries. Our ~9 ms of non-attention growth comes first: prof-lokinfer at C = 19k after ALLDONE
    - [x] code read 21:49: in the decode graph only attention_qkv_opt scales with C (QK-norm / RoPE / KV write fused in its prologue), so the extra ~9 ms is (a) attention slower in situ than in the micro-bench (KV read at C = 19k: 28 x 2 x 19k x 1024 x 2 B = 2.2 GB per step = ~5.5 ms at 400 GB/s on top of 3.4 GB of weights = ~8.5 ms: floor ~14 ms vs our 23 / llama.cpp 20.5), (b) clock / thermal drop late in an 80 s decode, or (c) host time per step growing with the output (pipeline_depth 0: CPU work adds directly). Discriminate with prof-lokinfer overhead (GPU busy vs gaps per step) + --power on a C = 19k decode
  - [x] (superseded: S10 / S11 closed by the user 2026-12-12) lead from the S7 Mac record vs mlx-qwen3-asr (2026-12-08T20-54-37): TTFT losers clip-30s / tts-dictation / clip-2min / ctx-long are prefill at M ~ 150-450 rows (0.54 ms / row at 400 rows vs mlx 0.44; 2 x 1.7e9 x 400 = 1.4 TFLOP should be ~0.1 s at full f16 rate) and the encoder at 3-4 windows (79.5 vs 67.4 ms): profile the clip-30s prefill (prefill GEMM shapes M = 400, K / N 2048 / 6144 / 2048 x 2, attention 400 x 420) and the 4-window encoder with prof-lokinfer
    - [x] 2026-12-09 12:53 ROOT CAUSE found: sustained-load GPU power cap. Back-to-back cold clip-30s requests: from request 4 on prefill 139 -> ~260 ms, encoder 48 -> ~100 ms (2x) until a 1 s pause; burst 1065 MHz / 18.8 W vs paused 1396 MHz / 27.3 W. Alone in the harness lokinfer wins clip-30s (TTFT 193.5 vs 242.3 ms, TPOT 9.44 vs 13.68) but draws 25.1 W busy vs mlx 13.6 W (~24 J vs ~18 J per request): the record's long scenario sequence caps us, never mlx. GEMM tiles ruled out (race M 247 / 401: no lever beyond +-3.5 % noise). Not the CPU spin-wait.
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) energy per request: J per phase (encoder / prefill / decode per token) for lokinfer vs mlx-qwen3-asr (prof-lokinfer power on each phase), then cut the hungriest phase's joules without losing time (Search online first: DRAM energy per byte on Apple silicon, decode energy per token MLX vs llama.cpp, power-aware kernel scheduling)
      - 2026-12-09 13:02 measured: decode 0.236 J / token at 1398 MHz, 0.184 at the capped 1052 MHz (= mlx's 0.186) for only +5 % time: our extra joules are the top DVFS state, which no app API selects (research passes 5-6: no governor docs, no clock hint; Low Power Mode is a user setting). Prefill / encoder energy moves only +-5 % across all raced tiles. BLOCKED: no lever in our code closes the 2 cells; asked the user how to treat them (accept as sustained-power cells / protocol decision / keep digging)
      - 2026-12-09 13:10 user: "keep digging", then "how was it solved" (Llama 3 had the same post-decode cap): the energy framing stays dropped (user 2026-12-01: target = time per op, power = diagnostic only). Llama closed it with time-based kernel fixes at the E2E shapes + a protocol check. Protocol checked: symmetric (one cool-down per engine block, same order). Method -> the Mac L1 scorecard vs MLX at every traced shape below
    - [x] research (agent, 2026-12-08): MLX picks 64x64 BK16 2x2 for every f16 shape on M2 Max (+ split-K when small), our 64x64 rejection predates the own core -> first L1 race: 64x64 vs mid / 32x32 on qkv / o / gate|up / down at M = 250 / 400 vs mx.matmul (research-asr-e2e/s10-prefill-mid-m.md)
    - [x] 21:32: isolated prefill 30 s = 137-185 ms (diary) vs 216 ms in the E2E stage: as for the encoder, measure kernel vs stage wall in the worker before the tile races
    - [x] encoder research (agent, 21:31; research-asr-e2e/s10-encoder.md): MLX runs the stem on all chunks at once (implicit-GEMM conv, channels-last; conv2 ~106 GFLOP = the biggest single op) and M = 416 GEMMs with a dense block-mask SDPA (<20 windows); suspects: our stem (per window / im2col / f32), per-window M = 104 GEMMs, conv1 bias + GELU traffic -> profile stem / conv_out / layers split first
    - [x] own code read 21:32: our encoder already fuses everything at M = 416 (suspects 2 / 4 / 5 out); the isolated 30 s encoder is 47.5-49 ms warm vs 79.5 ms in the E2E stage -> ~30 ms is outside the kernels (clock ramp after the CPU mel? per-shape planning? upload?): first measurement = kernel vs stage wall time in the worker
    - [x] record evidence 2026-12-08 22:14: in the short-clips-only session (2026-12-08T22-07-14) our tts-dictation TTFT is 127 ms vs 194-216 ms in the sessions that also run the long clips (ctx-short 115 vs 134-141): the same request is ~70 ms faster when no long clip ran before it -> machine / GPU state, not kernels (supports the clock / thermal hypothesis; measure in 7c)
    - [x] clock-ramp research 21:32 (Apple forums 702651 / 768160, MPS tuning hints): slow ramp, no hint API, alternating CPU / GPU phases stay low-clocked; levers if confirmed: mel on GPU / overlap encoder with the mel tail / opt-in keep-busy kick (s10-encoder.md)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) measurement staged 21:33: prof-lokinfer idle-gap qwen3asr_enc / qwen3asr_prefill (30 s) at idles 0.05-5 s with --profile, then --prewarm busy / --keepalive A/B + overhead (GPU start latency, gaps)
    - [x] targeted pass 21:25 (before ideas 1-3): fused gate|up SwiGLU = +10-13 % at best in published work (arXiv 2602.11808 / 2607.02521 / 2610.37200) -> after the tile choice; no public M2 Max 64x64-at-small-M number (Apple MPP guide, Turner metal-benchmarks) -> measure. Race 1 command staged (OURS_OPTS f16.steel_big_min_rows 128)
  - never skip ahead
    - [x] 2026-12-09 09:10 raw per-call data (perf/e2e-raw/2026-12-08T22-34-56): the 2 losses are VARIANCE, not speed: lokinfer clip-30s calls 222.6 .. 309.4 ms (encoder 52 .. 92, prefill 168 .. 215 on identical input, both stages slow together), round medians 294 / 249 vs mlx 248.4 / 247.9 (spread 0.5); tts-dictation 143 .. 206 vs mlx 171 / 175. Our fast calls beat mlx. Hypothesis: GPU clock (DVFS) not ramped / dropping during our request (pipeline_depth 0 = host gaps between command buffers; Apple forum threads 702651 / 768160: the governor raises clocks only on saturating command buffers; MLX's lazy graphs keep the GPU saturated). Next: prof-lokinfer power on 15 back-to-back clip-30s requests (clock per call) + overhead (GPU busy vs gaps), then A/B pipeline_depth 1 / 2 and a fused per-request submission
      - Search online first: done (developer.apple.com/forums/thread/702651, /768160; MPS tuning hints: 2.5 ms per empty command buffer, encode ahead)
    - [x] 2026-12-09 09:18 mlx per call: rep 0 of every scenario = shape compile (clip-30s 1503 / 470 ms, tts-dictation 1781 / 2906 ms) hidden by the per-round median; warm calls steady 241-248 (clip-30s) / 159-175 ms. Ours: later reps of a round often slower than rep 0 (r0: 230 -> 309 / 295; tts r0: 167 -> 206 / 206): points at power budget / clock drop under heat rather than a fixed per-request cost (speech_to_text.cpp:520 notes our decode graph spends the power budget sooner). Next: prof-lokinfer power (GPU clock + W per call) on 10 back-to-back clip-30s requests, ours vs mlx
    - [x] 2026-12-09 09:38 measured (prof-lokinfer power): 10 back-to-back clip-30s: ours TTFT 188-195 ms for calls 1-6 (prefill 137.7), then 228-274 (prefill 168-202); mlx steady 238-249 (prefill 174-175); busy GPU ours 26.5 W at 1356 MHz vs mlx 13.3 W at 1381. Per stage (tts-dictation, 25 calls): prefill-only (max_new_tokens 1) 123 ms steady at 37 W / 1396 MHz; full requests decode-dominated 22 W, clock sags 1396 -> 1237 MHz, request 700 -> 770 ms. Decode energy per token ~ equal (ours 22 W x 9.3 ms = 0.20 J, mlx ~0.18 J): we spend it faster. => the TTFT losses = prefill after a hot decode at a sagged clock. Lever: prefill (encoder + mid-M GEMMs) energy per request: the planned 64x64 / mid-M GEMM race now also scored in J (prof-lokinfer power per kernel case)
      - Search online first: done (Eclectic Light 'Power Modes and Apple Silicon GPUs' / M4 Pro full-on: sustained GPU power limits; Notebookcheck M5 Max sustained -10 %); next per step: MLX steel gemm tiles at M 250-400 (research-asr-e2e/s10-prefill-mid-m.md)
    - [x] 2026-12-09 09:52 tile screen (prefill-only, 25 calls, prof-lokinfer power): base 126 ms / 38.8 W, steel_big_min_rows 256 124 / 38.3, + swiglu_il 64x64x32_2x2 125 / 37.4, il only 122 / 38.1: all within noise -> no runtime-option win; the lever is a kernel change
    - [x] 2026-12-09 10:01 research pass 2 (agent, source reads): MLX steel 's' tiles 64x64x16 + split-K 2x for down / q / o / k / v at M <= 250, llama.cpp 64x32 NK 32, MFA 48x48x32 / 32x32x32 by register pressure; firmware power filter 300 ms (Asahi DT) explains the back-to-back sag (s10-prefill-mid-m.md)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) L1 race at M 150 / 250 / 400 (every Qwen LM GEMM), scored ms + J + back-to-back clock: tile sweep, split-K 2x, double buffer / bk 32, power pacing (after the S7 records: quiet Mac)
      - 2026-12-09 12:15 running at the traced losing-cell rows M 247 / 401 (perf/qwen3-asr-shapes.json): M 247 done: no tile beats base on time (per-cycle base best; down: nosplitk -2.7 %); split-K hides the tile on down -> nsk_* follow-up queued. Stage split of the losers: the LM prefill loses (+5 % / +11 %), encoder ties / wins; in-request prefill 184.6 vs 123 ms steady -> clock-sag measurement (idle-gap + GPU burn) queued after the race
      - Search online first: done 10:01 (s10-prefill-mid-m.md pass 2); per experiment: re-check our steel kernel's register count (Xcode GPU counters / metal-benchmarks occupancy table)
      - [x] 2026-12-09 10:04 tool written (not run: Mac recording): bench/kernels/race_qwen_prefill_gemm.py = the 4 LM GEMMs as the model runs them ([N, K] rms-qkv / o+res / rms-SwiGLU / down+res) x M 150 / 250 / 400 x arms (base, no split-K, 32x32x16, 64x32x32, 64x64x16 = MLX 's', 64x64x32, 64x64 double-buffered, own 48x48), one process per cell under prof-lokinfer power -> ms, W, mJ, MHz (perf/s10-prefill-gemm-race.json); ~96 cells x ~10 s + cool-downs
  - [x] lead from the S7 component bench (2026-12-09 01:30, 1 thread, perf/asr-components.json): resampler 44.1 kHz loses to torchaudio.Resample (same kaiser_best recipe) clip-2s 4.68 vs 0.25 ms, clip-30s 10.6 vs 3.9 ms (ours on all cores; 1 thread ~8x slower); 48 kHz we win. Every live 44.1 kHz mic push pays it
    - [x] 2026-12-09 11:54 recorded (perf/asr-components.json, 1 + 8 threads): closed by the GEMM path: #1 on every resampler row (1 + 8 threads)
    - Search online first: torchaudio _apply_sinc_resample_kernel (conv1d stride = orig, kernel cached per (orig, new)), polyphase FIR resamplers (soxr / libsamplerate / speexdsp resample.c, JUCE), Accelerate vDSP_desamp, Apple AVAudioConverter quality modes; issues about 44.1->16 kHz cost
  - [x] lead from the S7 component bench (2026-12-09 04:10): StreamingLogMel features() every 2 s grows with the input (5 min 178 ms, 20 min 3.64 s total vs batch 19 / 80 ms): each read rebuilds the whole normalized [chunks, 128, 100] copy (O(n) per update, O(n^2) per take); live-2min p50 is unaffected today but long takes pay it: profile, then return only new / changed chunks
    - Search online first: incremental feature caches in streaming ASR (NeMo cache-aware streaming preprocessor, sherpa-onnx online fbank, whisper-streaming / SimulStreaming feature reuse)
    - [x] 2026-12-09 10:06 research: kaldi-native-fbank (the sherpa-onnx / sherpa-ncnn front end) keeps frames and serves NumFramesReady / GetFrame(i) pointers into storage; its 1.22 Python API accept_waveform_and_get_frames returns only the frames new since the last call (one native call, no restack). Ours differs by the Whisper-style global max clamp (max - 8): a louder frame changes every normalized frame. Plan: keep raw log-mel chunks, return only new / changed chunks plus a 'clamp moved' flag (consumers re-read everything only then; window reuse already keys on the mel max)
    - [x] 2026-12-09 10:16 written, not built (Mac recording): StreamingLogMel::features() returns const Features& to a kept normalized buffer; MelExtractor::normalizeRows renormalizes only rows >= the previous call's stable count (edge + new rows) unless the clamp moved (then all); streaming.cpp takes the reference (no O(n) copy per update); binding timing loop no longer copies. Gate: unit 'streaming log-mel equals batch' (6 push patterns, loud event at 6 s = clamp move) + component row lokinfer-stream-100ms re-timed
      - 2026-12-09 11:30 built + gated: --check 32 mel rows 0 rejected (stream vs hf-numpy <= 3.1e-5); 1 thread 100 ms pushes + features() every 2 s: 2 s 0.25 ms, 30 s 3.13 ms, 5 min 178 -> 35.3 ms, 20 min 3640 -> 138 ms (26x, now linear). Research 11:30: Whisper's clamp is a global max (max - 8), so exact streaming needs full re-normalization when the max rises (TensorRT-Edge-LLM mel notes the boundary drift otherwise) = our design. Component rows re-recording (comp.sh, 1 + 8 threads)
  - [x] 2026-12-09 09:26 log-mel across cores (S10): 64-frame blocks split over dispatch_apply workers (>= 16 blocks each), every block alone at its fixed shape -> bits == single thread (new unit test: 25 / 61 / 130 s x threads 0 / 2 / 3 / 8); extract(x, n, threads) + binding threads arg (the bench passes --threads). Binding timing: 30 s 1.82 -> 1.15 ms, 5 min 18.0 -> 7.4 ms (8 threads 7.8 vs torchaudio 16.7), 20 min 75.5 -> 31.0 ms (8 threads 31.9 vs torchaudio 63.7)
    - Search online first: done (s10-frontend.md experiment 3: frame-aligned dispatch_apply, whisper.cpp per-thread frame split)
  - [x] lead from the S7 component bench: log-mel with 8 threads loses 5 min (19.5 vs 16.7 ms) and 20 min (79.7 vs 63.7): our mel is single-threaded (the clip-2s 'per-call cost' was a bench artifact, fixed 2026-12-09 03:45: 1 thread #1 everywhere); resampler 44.1 kHz (cached filter, 2026-12-09 04:08) loses 2 s 1.91 vs 0.25 ms, 30 s 7.2 vs 4.1 (1 thread) and up to clip-5min on 8 threads (62.3 vs 20.9 ms)
    - [x] 2026-12-09 11:54 recorded (perf/asr-components.json, 1 + 8 threads): closed by the threaded mel: 8 threads 5 min 8.94 vs hf-torch 16.6 ms, 20 min 36.8 vs torchaudio 63.8; 1 thread #1 everywhere (20 min 79.3 vs 143.3)
    - Search online first: whisper.cpp log_mel_spectrogram (threads, cached filters / window), MLX audio mel, kaldi-native-fbank, Accelerate vDSP FFT setup reuse (vDSP_DFT_zrop_CreateSetup cost), torch.stft small-input path
  - [x] shape list derived from the S7 scenarios (encoder per clip, prefill rows incl. context, live tail prefills on cached KV, decode positions)
    - Search online first (2026-12-09 11:33): trace-driven kernel benchmarks (arXiv 2607.14541: hot shapes from production traces, weighted by frequency), vLLM kernel autotune on the model's static dims (PyTorch blog), the guide's Llama 3 lesson (prefill chunks with their cached position, every decode position)
    - [x] 2026-12-09 11:35 tool written: bench/e2e/asr_shapes.py = every scenario once through the run.py lokinfer worker with LOKINFER_PROFILE=2 (rows per kernel name + int args), summed per scenario -> perf/qwen3-asr-shapes.json (op key -> calls + union). Run after the component re-record (GPU), then feed the GEMM race --m with the traced prefill rows
      - 2026-12-09 11:59 traced all 15 scenarios (Mac, ~5 min): 811 distinct op shapes; offline prefill rows 44 / 50 / 70 / 90 / 96 / 122 / 146 / 148 / 149 / 174 / 200 / 225 / 226 / 247 / 401 / 1167 / 1279 / 1473 / 1872 / 2048; live tail prefills 71 sizes 44..1459 (median 246); decode ranges per request from isl..isl+osl-1 (positions are runtime values, not kernel args); ctx scenarios checked (225 / 1167 rows vs 149). Race next at the losing cells' rows 247 (tts-dictation) / 401 (clip-30s)
    - [x] offline shapes 21:26 (research-asr-e2e/s10-shapes.md: prefill M 50..2048 chunks, decode C 50..19584, encoder 104 x 1..150 windows); live tail shapes after build_live
  - [x] Mac L1 scorecard: every shape won -- 792 / 792 (docs/impl-notes/qwen3-asr-mac-l1-scorecard.md, 2026-12-10 05:33)
    - Search online first: MLX steel GEMM tile rules (research pass 4), mlx-mfa notes (M1/M2 attention BK 32 at D 128), mlx-qwen3-asr encoder.py (dense windows < 20, per-window segments above; separate q/k/v Linears, erf gelu, fc2 clip)
    - [x] 2026-12-09 13:20 tools: ab_vs_mlx_gemm.py takes Qwen's options (drops "encoder:"-scoped keys) + MODEL=qwen3-asr-enc (encoder qkv / o / fc1 / fc2 / proj1 / proj2 vs mlx-qwen3-asr's Linears); ab_vs_mlx_attention.py HQ / HKV + variant "model" (the model's shipped options)
    - [x] 2026-12-09 13:40 tool fix: the wall-time / REPS races were biased (Llama scorecard method: GPU time only); ab_gpu_time.py generalized (MODEL=qwen3-asr LM 16 / 8 heads, MODEL=qwen3-asr-enc encoder + projector with the encoder graph's scoped options)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) LM GEMMs at every traced prefill row (44..2048), GPU time (wall-time numbers at 247 / 401 superseded; qkv 50 = 0.848)
    - [x] 2026-12-09 13:52 encoder fc2 104 "loser" 1.31 = idle-clock artifact of single calls: chained (CHAIN 16) 0.655 (qkv 104 0.535); MLX's split-K rule (f16.steel_splitk_rule, matmul.cpp v0.32.5) raced chained: no gain, reverted. All scorecard rows now chained (ab_gpu_time.py CHAIN at M > 1, encoder cases, wattn, ln)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) encoder GEMMs at every traced M (26..15597) + projector + window attention + layernorm: chained GPU-time run 13:52 (M 26 / 52 / 104 / 131 / 383 / 1455 / 3902)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) LM attention: prefill T@P (offline T@0, live tails at their KV positions), decode at the C ranges (CHAIN = 32)
      - 2026-12-09 16:56 race fix: the model runs attention_qkv_opt (QK-norm + RoPE + KV write + attention; one fused kernel at T = 1), the queued runs raced attention_gqa_opt alone -> new case lmattn vs mlx-qwen3-asr's rms_norm q / k + mx.fast.rope + cache slice writes + SDPA (q7); + rms (decode final norm) and embdev (decode embedding, ids on the GPU)
    - [x] S10 throughput rebuild (2026-12-09 19:00): every traced shape = 793 cells (bench/l1/qwen_cells.py; was a 290-cell subset), one xctrace per sweep + pipelined processes (ab_gpu_time.py flock), bench/l1/run_cells.py + score.py; full sweep running (3 processes); then fix losers by group — closed by the user 2026-12-12 (Mac 792 / 792, iPhone 765 / 775)
      - 2026-12-09 19:10 21 / 793 after 3 batches; serial runner (concurrent xctrace corrupts), MAX_CALLS 10, stricter block fit; f16.swiglu_il set for Qwen (gate|up loser); attention arms for the 127-165-row band + decode recheck queued
      - 2026-12-09 19:17 method fixed (window padding bug discarded the first results; 6-14 ms gaps keep the GPU clock steady; score = kernel / kernel time from one trace); sweep restarted from zero
      - 2026-12-09 19:30 sweep: 90 / 793 won (126 measured, 36 losers: prefill attention 161-515 rows at 1.00-1.13 under rep2mh = MLX steel replica, addpos 3-1200, decode 1@64 / 1@256); encoder window attention 16 / 16
      - 2026-12-09 19:41 107 / 793 (144 measured, 37 losers); cnn 15 / 15; the old 290 count was a hand-picked subset of the same traced shapes file (811 shapes since 12:00)
      - 2026-12-09 19:55 199 / 793 (236 measured, 37 losers; LM o 64 / 64 so far, emb all won)
      - 2026-12-09 20:09 303 / 793 (340 measured, 37 losers; LM o 88 / 88, down 80 / 80 so far)
      - 2026-12-09 20:19 347 / 793 (386 measured, 39 losers); new: encoder fc2 1455 1.028, encoder o 15597 1.012 (big-row encoder GEMM tiles: revisit after the sweep)
      - 2026-12-09 20:33 453 / 793 (496 measured, 43 losers); new: LM qkv 1 row 1.249 (rmsi GEMV 272 vs MLX 340 GB/s: f16.rms_gemv_fused arms queued), cert head random row 2.03 (real rows queued), standalone final norm 1.88 (the graph now runs the fused rmsnorm + cert head: race that op instead); encoder big-row GEMM tile arms queued
      - 2026-12-09 20:42 540 / 793 (584 measured, 44 losers); new: LM qkv 1872 1.001 (1279-2048 within 3 %: big-row LM GEMM band); gate|up 32 / 32 so far with swiglu_il
      - 2026-12-09 20:59 617 / 793 (661 measured, 44 losers); gate|up 88 / 88: swiglu_il flipped 1872 / 2048; scatter rows with overlapping intervals scored by cb span
      - 2026-12-09 21:12 FULL SWEEP (every traced shape measured): 746 / 793 won, 47 losers: LM attention 26 (prefill 161-515 rows, decode 1@64 / 1@256), addpos 10, emb 1167 / 1872 / 2048 (1.13-1.63), encoder fc2 1455 / o 15597 / proj2 15597 / window attention 3902 (<= 1.03), LM qkv 1 / 1872, cert head (random row), final norm (now fused in the graph); staged fixes applied 21:12
      - 2026-12-09 21:16 addpos 15 / 15 after the vectorized kernel (10 flipped): 750 / 793, 35 losers
      - 2026-12-09 21:24 decode 1@64 / 1@256 flips NOT confirmed (~1 ms samples: per-pair spread 0.79-1.79); tiny decode cells rerun with long samples queued
      - 2026-12-09 21:31 long-recording drift (later rows ~2x slower, self-check 1.00 -> 0.27 in an 84-row trace): arms row-major + 16-row chunks; prefill attention arms requeued (g2_rerun.sh)
      - 2026-12-09 21:38 cert head loses on real rows too (1.07-1.37, screen ~70 GB/s); lead: f16.cert_dense (dense head beat screen + fallback on M2 Max for Llama; Llama mac sets model.qk_cert_head 0): arm queued + per-dispatch profile queued
      - 2026-12-09 21:52 no-trace cb times larger still (401@0 1303 us vs ~537 kernels; gate|up 2048 81.7 ms ~8x; 1 row 1058 us ~5x) -> 21:55: implausible vs recorded E2E (decode ~0.57 ms / layer): a harness-specific state, unresolved; S11 resolves it with prof-lokinfer on the real model; gap analysis queued
      - 2026-12-09 21:57 gap analysis: one row alone in a recording is clean (401@0 cb = kernels, ratio 0.966); kernels back to back within a call -> the cb idle grows with live allocations in the process (per-cb cost, residency?): S11 lead (per-cb overhead vs live weights in decode)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 21:42 our cb = 1.7-2.3x our kernel time on big LM GEMMs (hidden by kernel / kernel scoring): no-trace check queued first (xctrace overhead vs real idle; if real -> S11 top item)
        - Search online first: done 21:40 (no published account of Metal System Trace inflating cb GPUStartTime..GPUEndTime; Apple: GPU window vs kernelStart scheduling; forum: power state variance) -> measure
      - 2026-12-09 21:48 G5 / G6: Llama tile options do not help LM qkv or encoder big rows; marginal cells (<= 3 %) move +-5 % between runs -> median-of-runs scoring (score.py), final verification pass
      - 2026-12-09 21:50 big-row GEMM ties (LM qkv 1872, encoder 1455 / 15597): tile arms queued (swizzle, 128x64, BK16 = MLX's choice, 48x48 = exact at 1872)
      - 2026-12-09 22:01 decode qkv GEMV: research -> ks8x1 idles half its simdgroups at K 2048; f16.gemv_nk_rms shape arms queued
      - [x] iPhone L1 (after Mac 793 / 793): same 793 cells (perf/qwen3-asr-shapes.json has mac-gpu traces only; op shapes are device independent), a phone runner on bench/external/iphone_kernel_race.py (batch many rows per app launch like bench/l1), MLX Swift KernelBench.swift build first
        - 2026-12-10 17:11 Mac done (L1 792 / 792, L2 42 / 42, E2E 12 / 12). iPhone BK256-twin WIP (uncommitted) passes tests/kernels/test_f16_nk_gpu.py on the Mac (4160 passed); waiting for the phone (user took it) to redeploy LokiHost and race
        - 2026-12-10 18:02 iPhone back (user). Resume: deploy LokiHost (BK256 twins) -> phone tensor_bk tests -> 3-cell pilot race (timing) -> loser A/Bs by family size (LM GEMMs 66 losers, prefill attention 31, ...) instead of finishing the full 775-cell sweep (user: sampled shapes, flip losers first). Interim 326 / 775 won (498 measured, 172 losers)
        - 18:23 deploy OK (LokiHost self-tests 96 / 97, 1 skipped), phone tensor_bk tests 128 passed. Option A/Bs (lokinfer side, baseline first + last): LM GEMMs (tile 64x64 / 64x128, BK 256, split-K 4, small tile) at o / qkv / down / gateup 44-1167 rows: no arm beats baseline beyond +-4 % (split-K 4: +16-24 % slower >= 149 rows; small tile <= 512: +26-61 % slower). Prefill attention attn_tensor_sg 4 / 2 / 1: <= 5 % (sg 2 at 90 / 149 rows), large rows noisy (baseline drift 14-20 %, phone fair). -> option tuning cannot flip these losers
        - 18:23 row probe: not an odd-row penalty (gateup 60 / 61 / 64 = 4.2 ms; o 296 / 303 / 304 = 2.8 ms) but TILE QUANTIZATION at small M: o 96 rows 0.949 ms vs 98 rows 1.217 ms (+28 % for +2 % rows: a 4th 32-row tile); gateup 128 rows 9.5 ms vs 96 rows 4.8 ms (2x). Next: research MLX's small-M / partial-tile handling on NAX (BM 16?), then a finer row granularity in our thin / tensor path for the last tile
          - Search online first: done 18:27 (agent read MLX HEAD c22548b matmul.cpp + steel_gemm_fused_nax.h + nax.h, MPP guide + SDK MPPTensorOpsMatMul2dImpl.h, llama.cpp b13039 mul_mm_tensor.metal): MLX on iPhone NAX never tiles below 32 rows. M <= 64 + transposed B = steel_gemm_thin_nax (32x32x64 matmul2d per simdgroup, K split 4, overlapped last tile m_off = M - 32 == our tensor_thin_shift 1). M > 64 = regular NAX BM 128 BN 128 BK 512, 16 simdgroups of 32x32, dead simdgroups skip the K loop -> the weights are read ONCE per 128 rows, while our thin path (<= 128 rows) re-reads them per 32-row block. MPP allows 16x32 / 8x32 simdgroup tiles (M, N multiples of 8 / 16). Levers: rows per threadgroup up to 128 (rb 4), a 16-row remainder tile, dead-simdgroup exit. Sources: github.com/ml-explore/mlx matmul.cpp, PRs #4640 / #4654; developer.apple.com MPP Programming Guide (2026-03-16)
        - 18:32 thin rb 2 A/B: every cell slower (o 96 0.95 -> 2.17 ms, gateup 61 4.27 -> 9.96 ms; fewer threadgroups) -> rejected. User: measure every cell first -> sweep resumed for the 277 unmeasured cells (chunks of 25, ~11 chunks x ~8 min = ~1.5 h), then fix losers by family
          - 18:35 full thin A/B (baseline first + last, drift <= 3 %): rb 2 x1.04-2.4 / x1.0-3.2 (two runs disagree: phone warming), bk 128 x0.92-4.1, rb 2 + bk 128 x0.95-3.1, ks 1 + rb 2 x0.96-3.0; gateup worst (x2.4-4.1). No thin option beats the defaults -> option space exhausted for small-M LM GEMMs
        - 18:35 sweep resumed for the 277 unmeasured cells (user: measure all 775 first, then a plan of attack). Docs / tools read meanwhile (diaries qwen3-asr + llama3 iPhone GPU, kernels/gemm + attention, profiling, prof-lokinfer, autotuning, benchmarking). Plan inputs:
          - phone tools: prof-lokinfer run -d iphone-gpu (per-kernel GPU time, --dispatch-times), overhead --ab, autotune --sweep (~2 min / 44 configs, confirm winners by A/B), ablation variant bits; NO hardware counters on the A20 and `lines` / `regs` cannot compile the _nax kernels
          - LM prefill attention (31 losers + 8 window): Qwen D 128 still runs the older v7 kernel; the blkpqf kernel that beat MLX x1.01-1.09 on the iPhone is D 64 only -> port blkpqf to D 128 = the biggest single lever
          - GEMM small M: option space exhausted (today's A/Bs + diary dead ends) -> kernel work (MLX: 128-row threadgroups, 16 simdgroups, dead-simdgroup exit for 65..128 rows; thin only <= 64)
          - embedding / scatter / add-pos: no iPhone tuning history, no options; runEmbedding validates ids on the CPU before dispatch
        - Search online first: MLX Swift kernel timing on iOS (MTLCommandBuffer GPU times), our iPhone playbook (one phone job at a time, run_in_background, devicectl console)
      - 2026-12-09 22:08 emb 87 / 87 after the vectorized gather (1167 0.333, 1872 0.865, 2048 0.461): 761 / 793 by the scorer (759 confirmed: decode 1@64 / 1@256 pending the long-sample rerun); kernel fixes committed 7a1155c
      - 2026-12-09 22:14 decode GEMVs: f16.gemv_nk ks4x4v8 set (qkv 1 row 0.624, gate|up 0.815, o 0.870, down 0.828 kernel / kernel); decode attention <= 1024 keys wins on long samples (0.53-0.78)
      - 2026-12-09 22:16 cert head: fused norm + cert 1.099, cert 1.05-1.22 on real rows; queued cert_dense (Llama's Mac finding) then the dense head x lm_head_ks 4x2 / 8x1 / 4x4 / 8x2 (cert_dense2.sh)
      - 2026-12-09 22:25 prefill attention: tuned g2 packed kernels win 150-1167 rows (0.84-0.95 kernel / kernel); tiered f16.attn_own rule set; all 87 prefill cells rerun under it (queued)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) encoder window attention 3902 (1.010, self-check 0.29): verify first (median pass); if real: single-pass window kernel or RB = 2 (research 22:35; attention is ~11 % of the pair at 3902)
      - 2026-12-09 22:39 784 / 793: LM attention 95 / 95 under the tiered rule (24 flipped); 9 left
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 22:46 cert head + final norm: profile 3.16 ms (screen + rescore) vs MLX dense ~2.5 ms; cert_dense alone 0.96-1.07 and it would break the fused-norm graph -> staged lk_f16o_lm_head_ks_rms (dense head with the norm folded in, same rounding) + test + race on real rows (dense_rms_apply.sh)
        - Search online first: done (Llama 2026-12-03 cert_dense finding, MLX gemv.h layout for the head shapes)
      - 2026-12-09 22:52 LM qkv big rows: swizzle / 128x64 no gain (1872 1.006-1.13); BK16 + 48x48 racing; then median verify pass (gated)
      - 2026-12-09 22:59 encoder 15597 rows: encoder:f16.steel_big 64x64x16_2x2 set (BK16, MLX's choice: fc2 0.974, o 0.993, proj2 1.013 kernel / kernel); verify pass decides proj2
      - 2026-12-09 23:06 LM qkv 1872: no tile option fixes the ~1 % tie (swizzle, 128x64, BK16, 48x48 all equal or worse); kernel-side candidates queued behind the verify median
      - 2026-12-09 23:16 LM qkv 1872: root cause = unaligned steel build at 1872 (69 vs 62 GPRs) though shift_m makes tiles full; config arm steel_big_min_rows 1900 queued; kernel fix (aligned twin under shift_m) in reserve
        - Search online first: done (research agent: MLX matmul.cpp align_M function constants, our f16_fused.metal:71-145)
      - 2026-12-09 23:23 cert group: dense head 8x2 0.989 (plain op); fused norm + dense v1 correct but 2.4-8.5x (norm re-summed per simdgroup) -> v2 (norm row once, then dense head) staged + raced next; decode GEMVs both win (qkv 0.826, gate|up 0.867)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) S11 first item: enc 300s profile shows 5.3 s e2e vs 144 ms GPU busy (harness or real)
      - 2026-12-09 23:31 LM qkv 1872 flipped: f16.steel_big_min_rows 1900 (qkv 0.971, o 0.926, down 0.923); encoder BK16 big tile set; committed
      - 2026-12-09 23:41 cert group: f16.cert_dense 1 + lm_head_ks 8x2 set (fused norm row once + dense head: median 0.986 over 3 real rows vs cert 1.030); transcripts pass; verify pass started
      - [x] 2026-12-10 01:16 package re-exported + shapes re-traced (792 op shapes -> 794 cells; prefill still runs a 1-row rmsnorm + lm_head_last per request)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 00:39 the E2E worker runs the EXPORTED package (graph + tuned options as metadata, exported before today's changes): re-export running, then the re-trace; afterwards every S11 / S12 run uses it
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 23:40 re-trace the E2E shapes with the current graph (bench/e2e/asr_shapes.py) after the verify pass: the trace predates the fused LN + GEMM encoder ops and the fused norm + head (the standalone final-norm cell is gone from the graph); map new op names in bench/l1/qwen_cells.py, sweep any new cells
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 23:42 cert head dense 8x2 verifies at 1.027 (s30): v8 dense head shapes staged (half the simdgroups idle at D 2048 with V 16), race queued after the re-trace
      - 2026-12-09 23:48 787 / 793 (verify in progress): left = cert head (v8 staged), final norm (re-trace), encoder fc2 1455 / o + proj2 15597 / window attention 3902 (verify pending)
      - 2026-12-09 23:54 verify rep 0: 790 / 793 (cert head 1.027, encoder proj2 15597 1.012, standalone final norm (obsolete op))
      - 2026-12-10 00:35 verify pass: 789 / 793 confirmed (medians of 3); 4 left with fixes queued (proj2 15597 mid tile, 272@0 tier, cert head v8, re-trace for the obsolete final-norm cell)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 01:21 encoder proj2 15597 (1.013, no tile option helps): fix A (aligned steel twin under shift_m) + full GEMM cell rerun queued
      - 2026-12-10 01:33 272@0: current rule wins on 3-run medians (0.990; g2_sg4 0.992, rep2mh 1.028); re-verify in the final pass
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 01:34 1-row norm: one-simdgroup kernel 40 us (worse) -> 256-thread half4 rewrite staged + race queued
      - 2026-12-10 01:43 1-row norm 40 -> 10.6 us (256 threads; MLX 8.5); register-resident version staged at the chain end
      - 2026-12-10 01:46 1-row norm as its own opt op (rmsnorm_row_opt_f16_gpu; the basic op stays the bit-exact reference); fix A re-applied (its test failures were the fast path's); chain2 (tests gate, races, GEMM rerun) running; package re-export after it
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 01:51 1-row norm 9.3 us vs MLX 8.0 = dispatch overhead -> norm folded into the dense head (prefill op + decode path, one dispatch) staged, test-gated after chain2
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 01:55 vocab head: MLX-gemv-like rows layout (no barrier, folded norm per simdgroup) staged after the fold (rows.sh)
        - Search online first: done (research 2026-12-09 22:00: MLX gemv.h / matmul.cpp gemv_axbpy layout)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 21:20 fix the 47 losers by group: Llama-vs-Qwen option diff candidates + staged kernels, one multi-arm recording per group (ARMS mode), kernel patches applied between recordings (emb vectorized staged)
        - Search online first: done for attention (19:35) and GEMM tiles (research agents); emb / addpos: MLX gather / binary vectorized loads
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) staged (apply after the sweep: scratchpad patch2/apply_and_rerun.sh): addpos vectorized 8 halves / thread (loser 1.2-3.2x at 30-1200 chunks: scalar kernel ~106 GB/s); Qwen decode attention one split -> direct write, no combine dispatch (loser 1@64 1.51, 1@256 1.32; Llama's rope_kv op already does it)
        - Search online first: MLX binary op kernels (vectorized N_READS loads, 1D grid), our own Llama decode notes (direct write, f16.attn_keys_per_split keys<=256:256)
      - [x] (superseded: S10 / S11 closed by the user 2026-12-12) prefill attention band 161-515 rows (rep2mh ties MLX): tuned GQA-packed kernel for ratio 2 staged (patch2/g2_packed.py: g2_sg8 / g2_sg4 _lzflfhv + aligned twins, division-free kv head); arms queued after the sweep
        - Search online first: done 19:35 (MLX sdpa.cpp BQ32/BK16 on M1/M2, metal-flash-attention tiles, llama.cpp flash_attn_ext + PR #16372, our parity plan)
      - [x] S11 item: our command buffers on big rows hold GPU idle time their kernels do not -- CLOSED 15:38: no (s111 span = kernel sum 1.00-1.04; s10 gaps = OS duty-cycling) (401@0 attention: 553 us of kernels in a 1856 us buffer, idle machine)
        - Search online first: done 10:58 (Apple counter-sampling docs: Apple GPUs sample only at stage boundaries;
          Metal 4 writeTimestamp precise granularity; forum 702651 no clock hint; forum 721349 tracked hazards serialize;
          MLX device.cpp: Untracked + unretained cbs + barrier only on real buffer conflict, 20-50 ops / 40-50 MB per cb;
          ggml-metal: few big buffers, barrier only on overlapping byte ranges, graph reorder for concurrency). Ours is
          already Untracked (gpu.cpp) but barriers EVERY dispatch (nextBarrier_ default true).
        - Next (after the L2 run, GPU free): (1) N vs N-1 dispatch chain cb-time difference = true in-chain cost per kernel
          (rules out per-dispatch timestamp artifacts); (2) chain with barriers removed vs with (barrier drain + tail wave);
          (3) GPU perf-state max vs normal (clock ramp); then fix the dominant cause
        - 11:45 S11 cb-idle item: bench/kernels/cb_idle_fwd.py (real LM graphs: no-timestamp cb busy + per-kernel GPU times of the same call). Throttled Mac (pressure 4): decode s10@150 = 142 kernels, kernel sum 16.9 ms in a 60 ms span; 7 gaps of 5.7-7.7 ms each at arbitrary points (attention -> o GEMM, swiglu -> down, ...) while the host had queued the next kernel 1-3 us after the previous one: the GPU is PAUSED by the OS (thermal duty-cycling), not waiting on lokinfer. Likely the 12-09 'cb idle on big rows' too. Decisive check queued: same run at pressure 0 (expect span / sum ~ 1)
      - Search online first: xctrace record / export options (instrument subsets: GPU-only saves as slowly as the full template), MLX steel GEMM tile choice for M~2048 N 12288 (research agent running)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) LM attention LOSER lmattn 104@0 1.252 (17:15, clean): Qwen's 16 / 8 heads never reach lokinfer's own prefill kernels (f16.attn_own, Llama's wins 0.69 at 128@0): runAttnGqa gates the whole own branch on q_heads == 4 * kv_heads, while the rep2* / g1 kernels are GQA-generic (kvh = qh / (q_heads / kv_heads)) -> per-variant gate (g4 variants need ratio 4, others q_heads % g == 0), then race rep2hlv / rep2mh / rep3 / rep4 on Qwen (build after the race queue drains: no C++ edits mid-race)
      - Search online first: done (Llama diary sources: MLX steel_attention GQA indexing, metal-flash-attention; our own rep2 notes)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) decode final RMSNorm LOSER rms 1 12.7 vs 5.4 us (2.363, clean; basic scalar lk_f16_rmsnorm + our per-dependent-dispatch gap): fold it into the cert head: screen kernel takes raw x + gamma (each threadgroup already sums x^2; normed x = half(g * half(x * r)) in registers, slack from the normed norm), threadgroup 0 stores the normed row, rescore reads it -> one dispatch fewer per token; new op rmsnorm_lm_head_argmax_cert_opt + decode graph + tests (after the queue)
      - Search online first: done (no published norm-into-LM-head fusion; llama.cpp kernel_rms_norm_mul = norm + scale only; our rms_gemv_fused pattern)
      - 2026-12-09 17:28 both fixes written and staged outside the tree (no C++ edits mid-race): attention per-variant gate; lk_f16o_cert_screen_rms + runCertImpl(rms) + op rmsnorm_lm_head_argmax_cert_opt_f16_gpu + decode graph + test_rmsnorm_cert_equals_rmsnorm_then_cert; apply + build + tests when the race queue drains
      - 2026-12-09 18:33 rep2sf rerun: behind rep2mh above 247 rows (401 1.059, 1167 1.095, 131@1465 1.098 trace/trace): out
      - 2026-12-09 18:25 empty traces root-caused: xctrace attach latency 18.8 s vs the script's fixed 4 s sleep -> wait for xctrace's start line (ab_gpu_time.py); rep2sf / g2_sg8 / g1_sg4 + decode arm requeued (q7c), then q8
      - 2026-12-09 18:10 rep4 out (1.33..2.4); rep2sf trace export empty on 6 / 7 rows -> rerun queued at the head of q8
      - 2026-12-09 18:02 arm rep3: no gain over rep2mh above 104 rows; MLX's trace time itself moves 2291..3213 us at 1167@0 between arms (contention): chosen rule gets a clean rerun before counting
      - 2026-12-09 17:58 arm rep2mh: trace/trace 247 0.914, 401 0.972, 1167 0.983, 2048 0.485, 131@1465 1.036 (quiet 0.990): best so far above 104 rows
      - 2026-12-09 17:50 arm rep2hlv: 44@0 0.805, 104@0 0.659 (clean, flipped); big rows disturbed (by trace 247 1.054, 401 0.865, 1167 1.053, 2048 0.514, 131@1465 1.068); other arms racing
      - 2026-12-09 17:43 applied + built; test_f16_cert_gpu 11 passed, fused/gqa_own 622 passed; attention arms racing
      - 2026-12-09 17:32 neither patch changes a kernel the queued races measure (the gate acts only with f16.attn_own set; the new op is used by the model graph only) -> applied right after the q7 sweep (q7b: apply, build, test_f16_cert_gpu + gqa_own incl. new 16 / 8 cases), then race attn_own rep2hlv / rep2mh / rep3 / rep4 / rep2sf / g2_sg8 / g1_sg4 on lmattn + the decode key-split arm; real decode rows for the cert head captured by teacher forcing (q14)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) LM down: 2026-12-09 17:01 44..174 win (0.693..0.883); 200..2048 disturbed for both engines (trace/ours-cb 0.15-0.2, MLX down 1872 > its gate|up) -> rerun queued (q11)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) LM gate|up: 2026-12-09 16:53 wins 44..1473 (0.729..0.994), LOSES 1872 1.017 / 2048 1.008 (the 64x64-tile rows): tile arms queued (q8)
      - Search online first: done (cuDNN GEMM+SwiGLU: 128x128 tiles, 32-column gate / up block pairing; our swiglu_il, 128x64 twins, one-loop SwiGLU)
    - [x] 2026-12-09 14:30 encoder window attention: every row wins (dependent qkv -> attention pair: 26 rows 0.317 .. 131 rows 0.658; 383 / 1455 / 3902: 0.371 / 0.095 / 0.332); the 26 / 52-row "losers" were MLX's concurrent independent repeats
    - [x] 2026-12-09 16:10 encoder GEMMs at 1455 / 3902 rows all win with encoder:f16.steel_big_min_rows 1024 + encoder:f16.steel_mid_max_rows 8192 (64x32x32 mid tile): o 0.946 / 0.961, fc2 0.938 / 0.942, proj1 0.971 / 0.966, proj2 0.957 / 0.988, qkv 0.992 / 0.506, fc1 0.975 / 0.994 (runtime_options.json); row 15597 to add
    - [x] 2026-12-09 15:45 LM qkv 70 rerun: 0.667 (every LM qkv / o row wins)
    - [x] 2026-12-09 14:40 encoder GEMMs 26..1455 (scorecard doc table): win except 1455 rows qkv 1.025 / fc1 1.012 / proj2 1.007 -> race 64-row tiles there (encoder:f16.steel_big_min_rows 8192 was tuned on whole-encoder time; script race_enc_big.sh) + add rows 3902 / 15597
    - [x] (closed 2026-12-09 16:58: the encoder graph no longer calls the standalone LayerNorm; its E2E op is layernorm_gemm_bias[_gelu]_opt, which wins every row, 16:45 line; the standalone kernel's few-row latency (26: 1.615) stays a diary note) encoder LayerNorm LOSER at <= 383 rows (26: 2.07, 104: 1.61, 383: 1.26-1.42; 1455+: 0.52-0.61): ~11 us latency per call; thread-count arms no gain (reverted). Next: fuse LayerNorm into the following GEMM (ln1 -> qkv, ln2 -> fc1, ln_post -> proj1): gamma / beta applied while loading A (folding gamma into f16 weights is not lossless), row stats per threadgroup
      - [x] 2026-12-09 15:40 one-pass kernel (f16.layernorm_1pass, lk_f16_layernorm_v4_1p: one float2 reduction, 2 barriers instead of 4): same accuracy, chained 26: 1.615 / 104: 1.492 / 383: 1.085 / 1455: 0.566 (was 1.906 / 1.660 / 1.328 / 0.417): faster, still losing
      - [x] 2026-12-09 15:58 per-dependent-dispatch gap probed: threadgroup 1024 no change; without our barrier the chained add = 3.0 us = MLX's 3.2 WITH barriers -> our MTL4 barrierAfterEncoderStages costs ~2.5 us per dependent dispatch at full power (the old 2.05 us table was Low Power Mode, 1-threadgroup kernels)
      - [x] 2026-12-09 16:20 barrier microbench at full power: every dependency form costs the same (104 threadgroups: classic concurrent + memoryBarrier 6.4-7.8, serial 5.9-6.9, MTL4 5.9-6.9 us; params ring +0); clocks per engine (prof-lokinfer power): MLX 488 vs ours 444 MHz on tiny chains. Barrier API not the cause; open question (MLX below raw Metal in the trace) -> S11
      - [x] 2026-12-09 16:45 LayerNorm + GEMM as one op (layernorm_gemm_bias[_gelu]_opt = LayerNorm dispatch + GEMM, as the LM's rmsnorm_gemm; encoder graph switched; one-pass LayerNorm now default): vs mx.fast.layer_norm + Linears, chained, every row wins: ln1+qkv 0.43-0.99, ln2+fc1 0.42-0.96, ln_post+proj1 0.59-0.92. True fusion (lk_f16o_gemm_ln, opt-in f16.ln_gemm_fused) lost at every row (stats re-read per column tile). Standalone LayerNorm kernel still 1.6x / 1.5x / 1.09x MLX at 26 / 104 / 383 rows (open: per-dependent-dispatch gap -> S11)
      - [x] (superseded) fused LayerNorm -> GEMM built 16:35: lk_f16o_gemm_ln (row stats per threadgroup + normalize the staged A tile; 32x32 / 64x32 / 64x64), ops layernorm_gemm_bias[_gelu]_opt (CPU = the two ops), f16.ln_gemm_fused, encoder graph uses it (ln1 -> qkv, ln2 -> fc1, ln_post -> proj1); 72 kernel tests pass (+ slow); one dispatch confirmed; race vs mx.fast.layer_norm + Linears running
      - [x] (superseded by the 16:20 line) barrier microbench at full power (scratch bench_barrier.cpp: grids 1..1664 threadgroups; classic concurrent + memoryBarrier buffers / resource, classic serial, MTL4 None / Device / setAddress pattern, independent) -> pick the runtime's barrier form; then fused LayerNorm -> GEMM (drafted: lk_f16o_gemm_ln, layernorm_gemm_bias[_gelu]_opt) if LayerNorm still loses
        - Search online first: done 15:57 (Apple barrier(afterEncoderStages:) + synchronizing-stages-within-a-pass docs, WWDC25 254: no cost numbers); CUTLASS example 37 (LayerNorm applied in the next GEMM's operand load), PyTorch free-normalization blog
        - Search online first: done 15:35 (MTL4ArgumentTable docs, WWDC25 205 / 254, forums 808632 / 750363: no published per-dispatch cost; MLX binary.cpp / utils.h get_work_per_thread)
      - Search online first: PyTorch "Towards free normalization: fusing normalization into GEMM and attention kernels" (prologue fusion), FlashNorm (arXiv 2407.09577: deferred normalization), our rmsnorm_gemm (M = 1 fused GEMV) + steel loader (lko_gemm_tile), MLX layer_norm.metal (8 elements / thread, two threadgroup_sum)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) conv stem (audio_cnn), lm_head (argmax / last), embedding / scatter_audio / add_pos_prefix
      - 2026-12-09 16:38 race cases written in ab_gpu_time.py: cnn (conv stem vs MLX conv2d x3 + gelu + conv_out), head / certhead (V 151936), scatter (chained, output -> next x; MLX = mlx-qwen3-asr _merge: index map once, gather + where per call), emb (independent repeats: conservative for us), addpos (view-chained); queued q5 / q6 after the LM gate|up / down / attention races
      - Search online first: done (mlx-qwen3-asr model.py _merge / embed, mlx-audio-swift Qwen3ASR.swift)
      - 2026-12-09 17:12 certhead (random hidden) 1.861 = the screen's documented worst case (random row |x| 45, no clear top -> all-rows fallback); real final-normed rows from the S1 captures (ref/*/g_f16w lm_norm last row: argmax == token 0, top-2 gap 7.6..18.1, |x| ~160) saved to ~/.cache/lokinfer/qwen3asr/bench/hidden -> races on s5 / s10 / s30 queued (q12); mid-transcript decode rows still to capture
      - 2026-12-09 17:12 cnn: ours cb 17.8 ms vs 0.23 ms by trace at 2 chunks, twice (MLX 0.41 ms): an in-call gap, not contention; cnn 4 / 8 traces empty + a traceback -> prof-lokinfer run qwen3asr_enc profile + cnn rerun queued (q13)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) scorecard doc docs/impl-notes/qwen3-asr-mac-l1-scorecard.md (like llama3-8b-mac-l1-scorecard.md); fix every loser by time
  - [x] iPhone L1 scorecard: 765 / 775 won, min 0.94 / avg 1.33 / geomean 1.29 / max 3.57 -- closed by the user 2026-12-11 23:05 ("good enough")
    - Search online first: done 16:44 (MLX Swift exposes no command-buffer GPU time -> phone-clock wall time over dependent chains, the Llama iPhone L1 method; mlx-audio-swift Qwen3ASR.swift: windows stacked by length, unmasked SDPA, LayerNorm + Linears, erf gelu)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-09 16:48 tools written: KernelBench.swift (lokinfer-baselines llama3-mlx-swift) + bench/external/iphone_kernel_race.py cases qlm:M:op / qenc:M:op (8 dependent calls) / qattn:T:pos:N / qwattn:M:N; ours compile-checked (12 cases); Swift build after the Mac races (quiet Mac)
      - 2026-12-09 16:50 user: iPhone busy, "finish with mac first" -> phone run stopped (no rows); iPhone L1 starts only after the Mac L1 scorecard has no loser
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 02:30 iPhone sweep tooling (while the Mac GEMM rerun runs; prep only, Mac still first):
      - Search online first: done 02:18 (no public mlx-swift per-shape harness; on-device timings drift across sessions,
        john-rocky/apple-silicon-llm-bench -> MLX and ours back to back per chunk, order alternating) + mlx-swift sources
        (MLXFast.RoPE offset, conv2d, which, slice assignment)
      - bench/l1/iphone_cells.py: 777 iPhone cells = the Mac trace minus clip-20min (mac-gpu only); 775 have a case
        (rmshead / certhead need the real head + cert tables on the phone: to write)
      - new cases both sides: qlmattn (the graph's attention_qkv_opt: the old qattn raced plain GQA attention, not the
        E2E op), qemb / qembdev, qscatter, qaddpos, qcnn, qrms; race tool: per-case errors, resident >= 64 MB inputs
      - bench/l1/run_iphone.py: chunked MLX app launch + lokinfer run, alternating order, resumable, --score
      - smoke 02:26: embdev 1 = 0.33 (win); qrms failed: installed LokiHost predates rmsnorm_row_opt -> redeploy 02:30
      - 02:31 LokiHost deployed (96 / 96 phone tests); head cases qhead / qrmshead added (real tables, s30 hidden):
        777 / 777 cells have a case. Smoke 02:38: cnn 3 0.36, rms 1 0.79, rmshead 0.54, certhead (plain prefill head) 1.42
    - 2026-12-10 02:47 fix A GEMM gate: proj2(enc) 15597 1.012 -> 0.979 (3902 0.972, 1455 0.947: re-verify x3); no GEMM
      regression so far (249 rows); Mac 791 / 794
    - 2026-12-10 03:10 a fix A gate batch (LM qkv 174..251) hung 10 min after xctrace attached: killed; run_cells
      BATCH_TIMEOUT_S 900 s (+ kills its xctrace); the 16 rows re-race after chain2 (qkv_fill.sh)
    - 2026-12-10 03:40 sequencing: commit_then_fold.sh (gate -> 2 commits -> fold -> rows), qkv_fill at post.sh's idle
      point (waiting for head options), then opts_set -> re-export (no C++ edit or rebuild under any running race)
    - [x] 2026-12-10 03:45 fix A gate clean (0 regression rows / 450 cells; 16 qkv rows re-race later): committed 07263f2
      + 0c6a0fc; fold step running
    - 2026-12-10 03:58 fold (norm in the dense head's single dispatch) LOSES: 0.98-1.12 vs two-dispatch 0.895 ->
      opt-in f16.lm_head_rmsf (fold_gate.py in rows.sh); rows layout races next against the two-dispatch baseline
    - 2026-12-10 04:00 rows layout failed its tests -> dropped (revert_rows.sh after the qkv fill); f16.lm_head_ks
      -> 4x4v8 (_why: 0.895 vs 8x2 0.947); prefill_tok applied by post.sh, tests passing; then opts_set -> re-export
    - [x] 2026-12-10 04:06 token-out prefill landed: tests green both paths; committed ace9fec + d0cd91e; re-trace running
    - 2026-12-10 04:44 re-trace: 792 cells, certhead + rms 1 gone; non-final prefill chunks (clip-5min / 20min) still
      ran the logits head -> prefill_tok for them too (staged, chunks.sh after final.sh)
    - [x] 2026-12-10 06:00 Mac L1 COMPLETE (recorded, docs/impl-notes/qwen3-asr-mac-l1-scorecard.md): 792 / 792 won vs
      MLX, 0 losers / unmeasured / unmapped (prefill_tok for non-final chunks removed the last unscored op)
    - 2026-12-10 05:28 RECORDED Mac L1: 792 / 792 won (0 losers, 0 unmeasured, verify x3); open: the unscored
      non-final-chunk logits head (chunks.sh removing it), then scorecard page + commit
    - [x] 2026-12-10 03:00 Mac final pass queued (final.sh, after post.sh): re-traced shapes -> perf/qwen3-asr-shapes.json,
      new cells race (run_cells DONE_FROM = earlier files), verify.py x3 on losers + >= 0.97 (now reads several
      result files, rmshead gets long samples), score
    - 2026-12-10 03:12 sweep restarted thermal-gated (chunk 2: half the cases "serious" on both sides; only ours waited
      for nominal): chunks of 10, cooldown to nominal / fair before each side, per-row thermal, rows count only nominal / fair
    - 2026-12-10 03:26 sweep throughput: ios_run_app's LokiHost restart waited 5 min for "nominal" per chunk ->
      LOKINFER_WAIT_ACCEPT=nominal,fair for the sweep; chunks of 25. Chunk 0: decode attention 0.25-0.44, prefill attn 50 1.11
    - 2026-12-10 04:22 interim iPhone score 89 / 142 measured (53 losers): families = encoder GEMMs incl. LN-fused at
      many M (proj2 131 1.67, fc1 1455 1.48, qkv 383 1.43), window attention (104 / 229 1.25), short prefill attention
      (122 1.50), LM GEMMs (gateup 247 1.18). Encoder tile A/B queued (iph_ab_enc.sh: tensor_tile 64x64 / 64x128 /
      128x128, tensor_fast, swizzle, small tile <= 512) after the attn A/B
      - Search online first: done 04:24 (MLX steel GEMM: BM / BN / BK + WM x WN simdgroups, bounds-checked edge tiles;
        a Rust port of it runs 32x32x16 2x2 at small shapes; smallest valid BM 16; another M5 kernel: 64x64 BK 16 per TG.
        MLX's host tile picker read 04:28 (mlx/backend/metal/matmul.cpp): NAX devices route (1) thin NAX when
        M <= 64 with transposed B (K split ks = 4, sn = 1 below 2048 rows: ours = encoder thin ks 2 -> the thin A/B's
        ks 4 arm is MLX's), (2) NAX split-K when K >= 3 max(M, N) or (max(M, N) <= 1024 and K > 2 max) (encoder fc2
        K 4096 at small / medium M: our f16.tensor_splitk* -> add arms), (3) regular NAX tiles 64x128 (or 128x128),
        BK 256, swizzle 2 (ours: 64x128 tile in the A/B; our BK is smaller -> candidate kernel change)
      - 06:02 NAX tiles' BK 256 twins written (f16.tensor_bk; ours BK 512 vs MLX's 256 on 's' / 'c'); Mac tests pass
        (no NAX on the M2: fallback); iph_bk.sh after the split-K A/B: deploy -> phone tests -> BK A/B
      - 06:09 window attention A/B queued (iph_ab_win.sh after the BK step): f16.attn_tensor_window 1 (tensor-op,
        default) vs 0 (SIMD kernel) at 32..1455 rows; Search online first: 2026-12-09 (mlx-audio-swift Qwen3ASR.swift:
        windows stacked by length + unmasked SDPA)
      - 04:30 split-K A/B queued (iph_ab_sk.sh, after the encoder-tile A/B): tensor_splitk 2 / 4 up to 512 / 1024 rows
        on fc2 (K 4096) M 32..1455 + LM down 90..401
    - 2026-12-10 06:25 interim 326 / 775 won (498 measured, 172 losers). Losers by family: LM down 32 (median 1.12; MLX
      runs these as NAX split-K: K 6144 >= 3 max(M, N)), LM prefill attention 31 (1.22), emb 18 (1.03), LM qkv 13 (1.13),
      LM o 12 (1.34), enc fc2 12 (1.28), LM gateup 9, window attention 8, enc proj2 7, scatter 7, enc o 6, addpos 6,
      enc qkv 4 (1.72), enc fc1 4, enc proj1 3. Next after the queued A/Bs: LM o / qkv tiles + BK on LM shapes.
      - 06:27 LM GEMM A/B queued (iph_ab_lm.sh, 7th step): tiles 64x64 / 64x128, BK 256, split-K 4, small tile on
        o / qkv / down / gateup at 44..1167 rows; Search online first: mlx matmul.cpp routing (read 04:28)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 18:35 iPhone sweep resumed for the 277 unmeasured cells (user: "measure all 775 first, then step
      back, strategize, plan of attack, use the docs + tools, go faster"); ~12 chunks x ~10 min, done ~20:50
      - Search online first: done 18:40 (3 source-reading agents): MLX NAX GEMM (fused 128x128 BK 512 16 sg, device-direct
        loads, no TG memory; thin only <= 64 rows; split-K NAX + f32 accumulate pass for every LM down), llama.cpp
        mul_mm_tensor_direct (one matmul2d over all K), Apple MPP guide (device-direct, static extents, Morton order);
        MLX attention_nax D 128 (bq 64 / bk 32 / 4 sg, f32 P, unroll_count(4), mem_none barrier mid PV), llama.cpp
        fa_tensor (lazy rescale threshold 8); MLX gather 4 B / thread, binary 1 elem / thread below 64k elems,
        mlx-audio-swift splices audio by concatenate (no scatter)
      - 18:50 analysis of the 498 interim rows: losers 43 < 1.05x, 60 at 1.05-1.2x, 69 >= 1.2x; ours / MLX summed GPU time:
        LM attention 0.45, cnn 0.38, o 0.92, down 0.99, qkv 0.98, gateup 1.06. Noise: our time not monotonic in the work
        (qlmattn 442 0.81 / 452 1.77 / 480 0.80 ms, rows thermal 'serious'; MLX 1473 6.4 vs 12.6 ms; emb 239 / 244 / 382
        2x their neighbours) -> one pass per cell is not trustworthy on a warm phone
      - plan of attack (cells flipped per hour): (1) second pass on every loser + <= 1.05 win, third on disagreeing cells
        (real losers only); (2) blk_nax pqf at hd 128 (template exists, hd 64 only; LM attention losers are all at pos 0);
        (3) BM-128 device-direct mid-M GEMM tile (65..512 rows, function-constant simdgroup count, shift-back edge) +
        in-threadgroup split-K for down (MLX pays an f32 accumulate pass); (4) encoder GEMMs; (5) emb >= 1459, scatter, addpos
    - [x] 2026-12-10 19:10 iPhone bench tooling waste removed (user: "why ship random values to the iPhone"):
      - Search online first: n/a (own tooling; MLX's KernelBench already makes its inputs on the phone: MLXRandom.normal)
      - race tool sent Mac-made random inputs over the cable (27-55 MB per GEMM case, twice: probe + timed; the 622 MB
        embedding table every chunk): now remote.Generated on the phone (LokiHost generates f16 too: server.cpp; big
        inputs uniform with the same mean / std); per-case thermal wait 300 -> 60 s; LokiHost restart accepts fair;
        chunks 25 -> 60 (each chunk swaps the MLX app and LokiHost: ~60 s). 4 cells 18 s (~4.5 s / cell, was ~12)
      - new bench/external/iphone_tune.py: many option arms x cases in one LokiHost session, rotated short rounds, ratio
        vs arm 0 + estimated ratio vs MLX from the recorded rows (no MLX app run while tuning); run_iphone.py LK_PASS=N
        = another pass on losers + wins by < 5 %
      - 19:12 sweep resumed with the fixed tools (~200 cells, est. ~40 min), then LK_PASS=2 (~35 min)
    - 2026-12-10 20:10 iPhone sweep of every cell done: 483 / 775 won (738 measured, 255 losers, 37 unmeasured = hot
      'serious' rows); speedups 0.48 / 1.20 / 4.01x. Chunks 1270 / 1467 / 875 / 205 s: our timed window was >= 2 s vs
      MLX's 30 runs -> heavy GEMM cases heated the phone (13 / 60 rows 'serious'); now >= 30 runs and >= 1 s (7 / 60).
      20:10 unmeasured rerun (37) then LK_PASS=2 on 343 cells (losers + wins by < 5 %), est. ~65 min
    - 2026-12-10 20:25 the afternoon option A/Bs (iph_ab_lm / attn / rb: attention sg, thin rb / bk / ks, tiles, BK,
      split-K: "no winner") are NOT trustworthy: each arm ran as one whole block after the previous, so later arms ran
      on a hotter phone (same cell qlm:61:gateup 4.27 ms in arm 0, 9.96-13.37 ms in later arms) -> re-test those options
      with iphone_tune.py (arms rotated per round) per loser band before writing any new kernel. Plan order: pass 2 ->
      option re-test -> blkpqf hd 128 (staged: scratchpad hd128/apply.py) -> BM-128 tile only where still losing -> small ops
    - 2026-12-10 21:50 pass 2 done (367 cells, 7 chunks, 21:50): iPhone L1 774 / 775 (517 best) (0.52 / 1.21 / 4.01x),
      257 losers (63 < 1.05x, 89 at 1.05-1.2x, 107 >= 1.2x), 103 cells where the 2 passes disagree (one win, one loss).
      Losers: LM down 52, qkv 48, o 34, LM attention 30, emb 22, gateup 20, enc fc2 13, proj2 7, fc1 6, enc qkv 6,
      window attn 6, enc o 4, proj1 4, scatter 3, addpos 2, head 1, rms 1. No more full passes: tuning from here.
      21:51 option re-test started (tune1.sh: thin 65-128 / mid 129-480 / attention sg arms, rotated rounds)
    - 2026-12-10 22:45 loser triage (per-row time vs rows, sweep rows): most losers are THERMAL NOISE on our chunk, not
      kernel speed: on loser cells ours/row jumps 1.5-1.8x (gateup 70-85 us/row vs the clean ~45-50) while MLX stays on
      its smooth curve (and many "wins" are MLX-inflated cells). Clean curves: gateup ours 7-10 % faster everywhere;
      down ~parity; GENUINE gaps: o / qkv at 280-500 rows (3-8 %), qkv 146-200 (~12 %); prefill attention similar
      (ours 272: 0.55 ms, 281: 1.05 ms). Mid-band options (splitk 0 / 4, tile 64x128 / 128x128, bk256, small_max_rows
      512): no winner (all x0.99-1.23). Plan: (1) a faster 129-512-row GEMM for o / qkv (research agent on MLX
      steel_gemm_fused_nax + llama.cpp tensor mul_mm running), (2) re-race the losers on a nominal-only thermal gate
      (run_iphone LK_PASS) -- noise flips, real gaps stay visible
      - 22:50 research (agent, source reads: MLX matmul.cpp:207-229 / nax.h:401-411 / gemm_nax.h:54-66, llama.cpp
        mul_mm_tensor.metal + PRs 20962 / 33917, Apple MPP guide 2.2-2.3.5, arXiv 2609.32237): MLX on the phone = 128x128
        x BK512, 16 sg of 32x32, device-direct register fragments (16x32x16 ops), RELAXED precision = true, swizzle 1,
        empty simdgroups skip the K loop -- our 64x128 tile is the same design except relaxed = false. Queued: naxr
        (relaxed tiles, Mac-only "no gain" 12-01) and swizzle 0 / 2 / 3 arms on the gap cells (o / qkv / down 150-480)
      - 22:42 tune_mid done (8 cells x 8 arms, 1272 s, 107 thermal waits): no mid-band option wins (best x0.99 noise);
        tuner time confirms the noise thesis (gateup 247: 11.19 ms vs MLX best recorded 12.27 = ~0.91x, a win)
      - 22:55 thin kernel at 129-512 (tune_thinmid): qkv 150 thin ks1 x0.948 (est 1.03 vs MLX best) -- small gain.
        NEW lk_f16t_gemm_mpp<OM, ON, BK, ES, NB> (f16.tensor_mpp = rows a-b, _tile / _bk / _sg): ONE matmul2d of OM x ON
        per threadgroup run by execution_simdgroups<ES>, A and B both device tensor views, float accumulator
        cooperative tensor live across K (research: llama.cpp mul_mm_tensor.metal 128x64 / 4 sg + PR 33917 device-view
        f16 weights; Apple MPP guide 2.3). Tiles 32x32 / 64x32 / 32x64 (1 sg), 64x64 (2 / 4 sg), 128x64 / 64x128 /
        128x128 (4 sg), BK 32 / 64 / 128. Mac tests 384 passed (fallback path); phone tests + 8-arm tune queued
        after the attention deploy (mpp_chain.sh)
      - 22:58 thin kernel at 129-512 (tune_thinmid): NOT a mid-row answer (o 303 ks1 x0.967 = est 0.99 vs MLX best, but
        o 442 x1.10-1.30, down 148 x1.13-1.34, qkv 200 noise) -> the MPP kernel is the mid-row lever.
        Non-LM-GEMM real gaps (best-row ratios): encoder GEMMs at 26-52 rows (fc2 1.45-1.46, o 1.18-1.26, proj1 1.11;
        memory-bound: MLX streams the weights at ~106 GB/s, ours ~72 -- thin ks 2 x 32 column blocks = 64 sg only) ->
        tune_enc.sh queued (thin ks 1 / 4, shift, thin off, small tile); encoder 1455 / 3902 rows 5-11 %; proj2 131
        1.66; window attention 103 / 208 1.18-1.27 (16 TGs of 7 sg at one window: latency-bound); head:8 1.41;
        emb 356-508 ~2 %; addpos 301 1.09; rms:1 1.09
      - 23:00 f16.attn_window_sg (max simdgroups per window-attention threadgroup; MLX NAX attention: 64-row query
        blocks of 4 sg -> 2x our threadgroups at one 104-row window) + test_attention_window_qkv_opt_sg (Mac 26 passed);
        phone test + tune (sg 16 / 4 / 2 / 1 on qwattn 103 / 208 / 229 / 1000) queued after the deploy (win_chain.sh)
      - 23:05 head:8 (1.41) = likely a bench artifact: MLX's 8 head calls are independent and overlap (8 x 622 MB table
        in 31.8 ms = 156 GB/s vs ours 111 GB/s, bandwidth-bound) -> the cell now races qhead:1 (one call per timing,
        as the model runs it; iphone_cells.py); needs a re-race on both sides. Same suspicion for qemb's ~2 % (8
        independent lookups) -- check after the GEMM work
      - 23:10 tune_enc (244 s): encoder 26-52-row GEMMs real gap 1.1-1.45x, no thin / small option helps (all ~70 GB/s).
        Source read: MLX takes split-K NAX when K >= 3 max(M, N) (matmul.cpp:1050) -> fc2 (K 4096, N 1024) at every row
        count; ours: split-K only >= 129 rows and the thin path wins precedence -> tune_encsk.sh queued (thin off +
        split-K 2 / 4 / 8 from 1 row, 64x64 tile). o / proj1 (K = N = 1024): no MLX split; gap ~15 us per call
      - 23:20 tune_swz (766 s): swizzle 0 / 2 / 3 no effect (x0.97-1.08; o 303 sw0 x0.973 one cell, o 444 sw0 x1.056).
        Real mid-row gaps vs MLX's best rows: qkv 150 1.08 / 179 1.17 / 303 1.22 / 478 1.05, o 303 1.02 / 444 1.05,
        down 303 1.08 / 442 1.05 -> kernel work (MPP kernel tune queued)
      - 23:35 encoder split-K: the first arms were void (our tensor split-K refused bias epilogues AND [K, N] weights --
        the encoder's layout). Fixed: lk_f16t_gemm_sk_nax_{tile} (TB = false twins) + bias / GELU / clamp through
        lk_f16o_sk_reduce_epi; test_gemm_bias_tensor_splitk (bias + residual, splits 2 / 4 / 8, Mac 21 passed =
        fallback). Deploy 2 + phone tests + split-K tune on fc2 26 / 52 / 103 / 229 / 383 queued (dep2_chain.sh)
      - 23:30 naxr (relaxed precision, MLX's setting): no gain (qkv 150 / 179 x0.997, 303 x1.03). Our 128x128 tile is
        18-28 % SLOWER than our 64x128 at 150-179 rows while MLX's 128x128 (same 16 sg x 32x32 design) beats our 64x128
        by ~16 % -> our steel NAX tile loses ~35 % to MLX's at identical config; MLX's fragment loads are the same 8
        scalar reads (nax.h:70-90), so not the loads. Open: K-loop / epilogue (runtime flags vs MLX function
        constants) / register pressure. The MPP kernel tune (queued) decides whether to fix the steel tile or replace it
      - 23:45 attention variants (qattn, 517 s): new hd128 builds pass on the phone (36 passed). Variant 1 (pointer
        advance) wins from 122 rows (452: x0.940 +-0.003, 281 x0.936, 179 x0.836, 122 x0.843; noisy below 452) but loses
        at 64 (x1.12); 3 similar (452 x0.952); SA 2097159 = no effect; PIPE 2055 / KPF 65543 lose at long T (x1.13 /
        x2.09). Next: tune_lmattn (variants 1 / 3 on the qlmattn losers, real op) -> if confirmed, a per-T variant rule
        (two pipelines; the option is one value today)
      - 23:55 window attention: f16.attn_window_sg no effect (x0.94-1.08). Root cause of the 1.24-1.38x: KernelBench's
        qwattn repeats were INDEPENDENT (MLX overlaps them on the GPU; ours run in order) while the model chains them ->
        new chained case qwattnc:M:N on both sides (repeat i + 1's q = concat(out_i, kv), same copy both sides; MLX app
        rebuilt), cells remapped; race of qwattnc + qhead:1 queued (race_wattnc.log). MPP GEMM: phone tests 384 passed.
      - 00:00 qlmattn re-measure (tune_lmattn, est vs MLX best): the recorded attention losers mostly win today
        (281: 0.81 baseline / 0.76 v1; 125 v1 0.985; 123 v1 0.995). v1 loses where (pos + t) % 32 == 0 (448: x1.08, 64:
        x1.12) because v7 then runs its compile-time ALIGNED twin. -> f16.attn_tensor_variant_unaligned (aligned calls
        keep v7a, unaligned calls run v1), test param u1; deploy 2 + phone test + tune queued (u1_chain.sh)
      - 00:20 qlmattn re-measure done (34 cells x 4 arms, 1666 s; est vs MLX's best rows): >= 200 rows all WIN (0.73-0.96
        with v1 unaligned / v7a aligned); 18 / 34 still lose, all at 50-180 rows (1.02-1.36; worst 88-103: 1.21-1.36).
        Theory: grid size -- iphone attn_tensor_sg = 8 -> 128 query rows per TG = ONE threadgroup per head up to 128 rows
        (16 TGs) vs MLX's 64-row blocks (32 TGs). tune_attnsg.sh queued (sg 4 / 2 x v1)
      - 00:30 MPP GEMM (one big op per TG) LOSES on the phone: 128x128 x2.1-2.7, 128x64 x1.09-1.42, 64x64/4 sg up to x1.08;
        only 32x64 / 1 sg ~par (x0.98) -> big multi-simdgroup MPP ops are slow on A20; MLX's per-simdgroup 16x32x16
        fragments are right. Line-by-line diff vs MLX gemm_nax.h: same loads, same mma, same barrier cadence; MLX adds
        `volatile int compiler_barrier` per K step (gemm_nax.h:66, blocks load hoisting = register pressure, which fits
        our 128x128 scaling worse than 64x128). -> f16.tensor_vb (VB twins of the 3 transposed-B tiles), Mac 128
        passed (fallback); phone test + tune queued after deploy 2 (vb_chain.sh)
      - 00:40 qwattnc (chained window attention, both sides) race: WINS at 26 / 27 (0.93), 182 (0.96), 383 (0.87), 1455
        (0.94), 3902 (0.92); LOSES at 32 1.20, 52 1.13, 71 / 72 / 78 1.29-1.32, 103 / 104 1.45, 130 1.15, 131 1.06,
        156 1.02, 208 1.01, 229 1.03 (fair). MLX jumps at 32 rows (0.166 vs 0.208 ms at 26: its aligned path).
        tune_attnsg partial (qlmattn, est vs MLX best): 98 1.37 -> 1.19 (sg 2 + v1), 122 1.25 -> 1.13 (sg 4 + v1),
        50 ~par; 127 noisy. Research: MLX NAX attention instantiates bq 64 only (D 128; mlx issue 3826 asks for bq
        16 / 32: short qL runs the masked partial tile). Next: prof-lokinfer run -d iphone-gpu on wattnc 104 / 208
        (prof_wattn.sh) -> attention vs concat GPU split before any kernel change
      - 00:43 prof-lokinfer run -d iphone-gpu wattnc104 (4 x (attention + concat)): e2e median 0.188 ms (n 4325; GPU busy
        0.118: attention 21 us / call at 2.1 TF/s, concat 8.5 us; idle 0.070) vs the race row 0.376 ms (MLX 0.258);
        wattnc208 e2e 0.301 vs race 0.326. The race's small-row times do not scale with work (104 > 130 > 156 > 208):
        sanity rule broken -> those rows are not trusted until iphone_tune re-measures them (arm0 vs MLX best).
        tune_attnsg done: sg 4 + v1 at 98-165 rows -7..-13 % (est 1.37 -> 1.19, 1.25 -> 1.13, 1.14 -> 1.04); 281 / 448
        sg 8 best; v1 helps unaligned long rows (1459: 1.23 -> 0.94). -> f16.attn_tensor_sg_short "R:N" (t <= R -> N
        sg, dispatch time) + window kernel variants f16.attn_window_variant (16 unguarded vector K / V / Q loads, 8
        relaxed, 32 half4 stores; the window kernel guarded every scalar load). Mac tests pass (Mac = fallback path);
        deploy 3 + phone tests + tunes queued (winv_chain.sh)
      - 00:50 research (LM GEMM 96-480 rows): BaseRT (arXiv 2607.19438, M5 cooperative-tensor GEMM, 3.9x MLX at pp128):
        operands read straight from device memory, accumulator cooperative tensor resident across K, no threadgroup
        staging -- the same design as ours / MLX; no tile sizes in the paper, kernels not in the public repo (headers
        only). Nothing new to try beyond the queued VB arms.
      - 00:50 encoder split-K tune (deploy 2; est vs MLX best): fc2 26 1.46 -> 0.90 (min_rows 1, splits 4), 52 1.17 -> 0.84
        (splits 2; 4 = 1.005), 103 1.05 -> 0.96 (splits 4). FLIPS. Only [K, N] encoder GEMMs with K >= 3 max(M, N) under
        129 rows change (<= 128-row transposed-B GEMMs take the thin path first). f16.tensor_splitk now takes a rows rule
        (picked per call); Mac 28 passed; phone test queued after deploy 3 (skr_chain.sh). Rule written after 229 / 383.
      - 00:55 229 / 383: 383 splits 2 best (current); 229 all arms equal and slow (3.5 ms > 383's 3.3: heat right after
        'serious'; sweep best 1.04) -> re-race. RULE WRITTEN (iphone-gpu): f16.tensor_splitk "rows<=40:4; rows<=64:2;
        rows<=128:4; *:2", f16.tensor_splitk_min_rows 1 (was 2 / 129). vb_chain re-gated on deploy 3 (the old engine
        reads the rule string as 0). u1 tests: u1 12 passed; s4u1 12 failed on deploy 2 (option not built there; re-run
        on deploy 3).
      - 00:59 u1 tune (deploy 3, 10 qlmattn cells): variant 1 on unaligned calls best or tied on 10 / 10 (44 1.04 -> 1.01,
        98 1.36 -> 1.24, 122 1.32 -> 1.12, 165 1.14 -> 1.05, 1459 1.02 -> 0.97). RULE WRITTEN (iphone-gpu):
        f16.attn_tensor_variant_unaligned 1. Still losing at 44-401 -> sg_short tune next (winv_chain).
      - 01:05 deploy 3 phone tests: window variants + s4u1 54 passed, split-K rule 28 passed, VB 128 passed. Window tune
        (partial): v56 32 1.21 -> 1.05, 52 1.14 -> 1.07, 72 1.30 -> 1.13; v16 104 1.51 -> 1.24. arm0 at 104 = 0.393 ms in
        the tuner too vs prof e2e 0.188: same run2 path (prof engine.py rcall), differences = Generated vs inline inputs
        -> harness_diag.sh (default vs LK_DEVICE_INPUTS=1 x2 rounds + prof) queued.
      - 01:08 window tune done: v16 x0.82-0.95 on all 8 cells (mean 0.873; est vs MLX 32 1.09, 52 1.08, 72 1.15, 104 1.24,
        130 1.10, 229 1.00, 383 0.80, 1455 0.81). RULE WRITTEN (iphone-gpu): f16.attn_window_variant 16. Short windows
        still lose on the harness numbers -> harness_diag decides whether that is the kernel or the harness.
      - 01:10 VB (volatile compiler barrier) NO GAIN: qkv 150 x1.003, 179 x1.047; 128x128 tile x1.21-1.27 -> dropped (tune
        stopped after 2 cells: heat). The phone ran hot through the queue: our qkv 179 = 4.63 ms vs 150 = 2.80 (+65 % for +19 %
        rows, same 3 row tiles; MLX's best rows +12 %) -> absolute est ratios from long queues are heat-biased; arm-vs-arm
        ratios inside a cell stay valid. Final verdicts come from the alternated re-race.
      - 01:12 sg_short 200:4 on top of the v1 rule: 50 x0.999, 98 x0.969, 122 x1.023, 165 x1.012, 281 noisy -> NOT applied
        (the 00:40 sg gain was mostly v1's, now in the baseline). Attention 50-180 still 1.04-1.30 (heat-biased est).
      - 01:16 HARNESS DIAG (harness_diag.sh + prof_attn2.sh): race default vs LK_DEVICE_INPUTS=1 (fixed: Generated specs were
        uploaded as objects) identical (104: 0.385 / 0.382, 32: 0.181 / 0.180) -> not input handling. prof-lokinfer on the
        SAME wattnc104 model: 0.332 ms right after the races, 0.188 six seconds later, 0.302 right after qattn 281 ->
        the GPU drops clocks for a while after heavy work (attention 21 <-> 48 us / call). Small cells depend on what
        ran before (both engines run the same case order). est vs MLX-best is biased; only alternated paired rows count.
        qattn 122 GPU 50 us / call, 281 74 us / call (same state).
        -> fresh alternated re-race of the families the new rules changed into iph3/sweep3.jsonl (chunk 6; batch 1 =
        qwattnc + qenc:fc2, 36 cases ~20 min; run_iphone kinds now take kind:op tokens); then qlmattn in 2 batches.
      - 01:20 research (pin the GPU clock for small cells): Xcode's device condition 'GPU performance state' (min / medium /
        max) exists but is GUI-only (developer.apple.com/forums/thread/734696: not readable from code); devicectl has no
        condition command (checked `devicectl help device`); pymobiledevice3 `instruments condition set` could (3rd-party,
        needs a sudo tunnel on iOS 17+) -> parked; method stays alternated pairs + medians. Batch 1: 78 s per 6-case chunk.
      - 01:31 fresh batch 1 (iph3/sweep3.jsonl, new rules): 24 / 36 won. Window: 104 0.78, 131 0.81, 383 / 1455 / 3902
        0.80-0.82, 26 / 27 / 32 win; lose 52-78 1.09-1.17, 156 1.15, 182 1.10. fc2: 26-32, 71-208 win (0.55-0.99); single
        rows jump ~2x on BOTH sides (ours 52 = 1.24 ms, 71 = 1.00, 78 = 2.20; MLX 103 = 1.23, 104 = 2.20) -> one row per
        cell is not a verdict: LK_PASS=3 passes on sweep3 after the qlmattn batch. fc2 3902 69 vs 28 ms (was 30 vs 30):
        rotated A/B new vs old split-K settings running (fc2big.sh; split-K cannot fire at 3902: K 4096 < 3 x 3902).
      - 01:33 fc2big A/B: 1455 10.72 / 10.72 ms, 3902 32.1 / 31.9 ms (new / old split-K) -> no regression; 69 ms = noise.
        But big-M GEMMs trail MLX: fc2 3902 32 vs 28 ms (1.08-1.15), encoder 1455 GEMMs 1.0-1.1. MLX (12-09 source read):
        M > 64 = BM 128 BN 128 BK 512, 16 simdgroups; our auto tile never picks 128x128 (loop starts at 64x128; 128x128
        lost at 150-179 rows) -> big-M tile tune queued after the qlmattn batch (bigm.sh: 128x128 / + swizzle 2 / 64x64
        on fc2 3902 / 1455, proj2 / qkv 1455, LM qkv / down 1459, o 1167).
      - 01:48 qlmattn fresh pass (36 / 94 so far): 20 won. Decode 0.25-0.40; 200-401 rows 0.74-0.84; 44-150 rows ~1.00-1.05
        with 1.15-1.31 outliers next to winners (118 1.03 vs 120 / 122 1.29) -> latency-bound on both sides (4 calls in
        0.25-0.45 ms vs 20-50 us of kernel) + GPU-state noise. Our wait already spins on the shared event (gpu.cpp
        waitEvent, wake-up tuned 12-01 / 12-02): no submission lever. -> LK_PASS=3 passes on sweep3 losers after the pass.
      - 02:15 fresh pass done: 78 / 123 measured cells won (45 losers). HARNESS BIAS FOUND: qlmattn 'mlx-ours' chunks median
        0.782 (73 % won) vs 'ours-mlx' 0.999 (50 %); 312-335 / 394 / 412 / 495-515 lost 1.1-2.0 only in ours-mlx chunks
        while neighbors won 0.71-0.76. Cause: ios_run_app idles 30 s (--settle) before every MLX launch; run_ours had no
        settle, so in ours-mlx chunks ours ran right after the previous chunk's ours (~2 min of load, clocks down).
        FIX: run_iphone.run_ours sleeps the same 30 s (OURS_SETTLE). LK_PASS=2 + 3 passes on sweep3 losers with the
        fixed harness queued after the big-M tune (pass3.sh). Old 775-cell sweep: no order bias by family (qlm 1.005 /
        1.004), so its GEMM losers are not explained by this.
      - 02:18 big-M tile tune: fc2 3902 128x128 x1.052, + swizzle 2 x1.048, 64x64 x1.57 -> 64x128 stays (tile is not the
        gap). Next suspect: the encoder's [K, N] weights run the NN kernel while MLX's Linear runs transposed B. New race
        cases gnt / gnn:M:N:K (8 chained residual GEMMs, NT vs NN + bias) on fc2's shape at 1455 / 3902, ABBA (ntnn.sh).
      - 02:24 big-M tile tune done (7 cells): 128x128 x1.01-1.09 everywhere; 64x64 x0.97-0.98 on encoder proj2 / qkv 1455
        but x1.06-1.57 on fc2; LM o 1167 identical across arms; down 1459 noisy (+-0.1). No tile rule.
      - 02:35 NT vs NN race (gnt / gnn, fc2 shape, ABBA): 3902 rows NT 25.7 / 25.8 ms vs NN 29.7 / 29.4 (+15 %); 1455
        NT 10.09 / 10.09 vs NN 10.59 / 10.66 (+5 %). NT at 3902 beats MLX's 28 ms -> the encoder's [K, N] layout (NN
        matmul2d) is the big-M gap. Research: no public NT vs NN numbers (MPP guide, WWDC26 330: transpose flags only).
        Kernel fix first (no model change): f16.tensor_trb = [K, N] tiles gather [N, K] fragments (lkt_fload_tr) and
        run the transposed-B matmul2d (lk_f16t_gemm_nax_*_trb). Mac 24 passed (fallback); deploy 4 + phone test + tune
        on 8 encoder big-M cells queued (trb_chain.sh). If the gather costs more than it saves: transpose the encoder
        weights at load + NT ops with bias / GELU / clamp epilogues.
      - 2026-12-11 02:55 LM attention 88-155 rows (consistent 1.08-1.38 over 2 fixed-harness rows). Research: MLX NAX
        prefill (steel_attention_nax.h main): BQ 64, BK 32, 4 simdgroups x 16 q rows, Q / K / V straight from device
        (no threadgroup staging), causal by loop bounds + elementwise mask only past kb_min_causal; grid (ceil(qL/64),
        H, B), GQA = per-q-head threadgroups re-reading the shared kv head (no packing). Ours on the iPhone: tensor v7,
        sg 8 (128 q rows per threadgroup -> 1 threadgroup per head at 122 rows = 16 threadgroups vs MLX's 32).
        Queued: prof_qlm.sh (per-kernel split prologue vs attention, 64 / 122 / 281 rows) and own_chain.sh (iPhone
        tune: f16.attn_own rep2mh / g2_sg4 / g2_sg8 (Mac winners, never raced on the iPhone) and tensor sg 4 on
        qlmattn 64 / 98 / 122 / 134 / 155 / 281).
      - 03:00 sweep3 after pass 2 (fixed harness): 87 / 130 measured cells won, 43 losers: LM attention 30 (88-155
        rows 1.05-1.38, also 394 / 508 1.38-1.41, 324 / 515 / 1167 / 1872 1.06-1.10), window 8 (52-78, 156-208:
        1.07-1.14), encoder fc2 5 (3902 1.77 = outlier row, 78 1.41, 52 1.16, 383 / 229 1.06-1.08). Pass 3 running.
      - 03:20 pass 3: 91 / 130 measured won, 39 losers (LM attention 30: 88-155 1.03-1.30, 394 / 508 / 1167 1.31-1.41;
        window 6 at 1.09-1.14; fc2 3902 / 383 / 229). Pass 3 lost its last 2 chunks: the race process hung 7 min in
        getaddrinfo (mDNS _mdns_search_ex) on the phone's .coredevice.local name while a fresh lookup answered at once
        -> python/lokinfer/remote.py _resolve: lookup in a thread with a 10 s limit (a timeout = gaierror = the
        existing retry path). (Editing remote.py live broke the TRB tune mid-import: killed + requeued, trb_tune.sh.)
      - 03:22 attn_own race on the iPhone = no-op: the tensor path (f16.attn_tensor, Apple10) is checked before the
        own branch, so all arms ran the same kernel (x1.000). Requeued with f16.attn_tensor 0 + own variants, tensor
        sg 4 / 2, and qattn:122 (attention only) next to qlmattn:122 in one session = the prologue's share (own2.sh).
        prof-lokinfer on the phone cannot profile qlmattn (mutable cache inputs; needs --force while a race runs).
      - 03:29 f16.tensor_trb LOSES on every encoder shape (iphone_tune, 4 rounds, arm vs arm): fc2 3902 x1.036, fc2
        1455 x1.052, fc1 1455 x1.087, qkv 1455 x1.152 -- the per-lane transposed gather (8 scalar loads per fragment)
        costs more than the NT matmul saves. Kept off (option stays for the record). Fallback built as one patch
        (scratchpad enc_nk_patch.py, applied when the phone queue drains): [N, K] encoder weights folded to disk
        (fold_enc_nk, mmap: no second resident copy) + gemm_bias / gemm_bias_add / gemm_bias_add_clamp /
        layernorm_gemm_bias[_gelu] _nk_opt ops (runOptGemm / runLnGemm Nk flag -> the transposed-B tensor GEMM) +
        model.enc_weights = "nk" + race cases qenk:M:op + test_encoder_nk_ops (each vs its [K, N] twin).
      - 03:37 own2 (iphone_tune, 4 rounds): own kernels with f16.attn_tensor 0 lose to the tensor path at depth (394 /
        508 rows x1.8-2.4), noisy at 98-122 (x0.86-1.21). attention-only qattn:122 0.329 ms vs the whole op
        qlmattn:122 0.347 ms: the QK-norm / RoPE / KV-write prologue is ~5 %, the gap is the attention kernel. tensor
        sg 4 best arm at 98 / 122 / 394 (x0.65 / 0.79 / 0.94; the 12-11 00:00 tune had it x0.97-1.03): noise-
        controlled 8-round tune queued (sg4.sh: arms {}, sg 4, {} again = the noise floor).
      - 03:38 the qlmattn 394 / 508 "losers" were harness rows: 508 had 2.04 (01:17-02:15 sweep, ours-first chunk =
        the settle bias fixed 02:24) and 0.78 after the fix; tune est 0.785. Scoring sweep3 without the 64 pre-fix
        ours-first rows (iph3/sweep3f.jsonl): 73 / 104 measured won, 31 losers, 26 cells back to unmeasured (re-race
        them on the fixed harness). LM attention 88-155 rows still lose (1.03-1.34): real.
      - 03:40 the official sweep (iph/sweep.jsonl, pre-fix harness) re-scores 510 / 775 now (517 quoted before more
        rows were appended); without its ours-first rows 292 / 487 measured (60 % vs 66 %): the pre-fix bias is not
        one-directional -> the clean count needs a full re-sweep on the fixed harness (~4 h at 6 cases / 110 s: split
        into <= 30 min parts) after the loser families' fixes land.
      - 03:44 enc_nk patch applied (no phone job running): Mac test_encoder_nk_ops 7 passed (+ trb / gemm_bias_add 103
        passed), deploy 5, phone 7 passed. fold_enc_nk 2.1 s, 582 MB (mmap). Whole encoder (Mac GPU opt) with
        model.enc_weights nk vs kn: BIT-IDENTICAL at 1 / 4 / 15 chunks (13 / 52 / 195 rows); the graph runs the 5
        *_nk_opt ops. build_encoder now strips model.* before compile (the runtime rejected the key). Next: the
        iPhone tune qenc vs qenk (ABBA, 9 shapes) -> model.enc_weights = "nk" rule on iphone-gpu if it wins.
      - 03:50 qenc vs qenk fc2 3902 ABBA: 29.9 / 30.6 / 32.0 / 32.7 ms = NN 31.3 vs NT 31.3: our NAX GEMM is NOT
        faster with [N, K] weights. The 02:35 gnt 25.7 ms was MPS: gemm_add_nk has no bias, and the global
        f16.mps_gemm_min_rows = 1024 sends epilogue-free [N, K] GEMMs to MPSNDArrayMatrixMultiplication (the encoder
        scope sets 0 = off). So the big-M gap = MPS's GEMM vs ours (NN / NT / TRB all ~31 ms, MLX 28, MPS 25.7): tried
        and failed -> Apple kernel allowed (policy 2026-11-14). Built f16.mps_gemm_epi (mps_epi_patch.py): [N, K] GEMMs
        WITH bias (+ clamp / GELU) on MPS (res + x w^T via its residual source), then lk_f16_bias_epi4 (half4, in
        place) adds the bias + activation. One extra rounding (MPS's output before the bias; bounded by the
        intermediate: test tolerance + round_tol(intermediate)). Mac test_encoder_nk_ops 14 passed (both paths).
        Queued mps.sh: deploy 6, phone test, tune qenk arms {} / MPS from 1024 rows / from 256 rows on 10 shapes.
      - 03:55 tensor sg 4 noise-controlled (8 rounds, duplicate baseline arm = +-0.1..0.2 % floor): 64 x1.004, 98
        x0.971, 122 x1.025, 281 x0.973, 394 x1.036 -> mixed, no rule (the 03:30 "x0.61-0.79" was noise). LM attention
        time follows the longest simdgroup's chain of dependent 32-key blocks: 122 -> 134 rows (4 -> 5 blocks) +26 %;
        98 rows (0.382 ms) slower than 122 (0.358) and 134 (0.452) slower than 155 (0.387): small (pos + t) % 32
        remainders slower (row sweep qattn 64-160 queued, rows.sh). Research (llama.cpp fa_common.metal: simdgroups
        share each key block's columns, 3 barriers per block, Q 8 / C 64; MLX steel_attention_nax: 64-row blocks, no KV
        split) -> built f16.attn_tensor_ks "R:K:N" (ks_patch.py): each 16-row query block's key range split over K
        simdgroups (interleaved blocks), (m, l, O) merged once in threadgroup memory (flash-decoding's split-KV, one
        threadgroup); v7 / v7a / v1 twins, KS 2 / 4, hd 64 / 128; attention tests ks24 / ks22 / ks44 / ks24u. Mac build
        OK (tests skip: no Apple10); rides deploy 6; ks.sh = phone test + tune 8 shapes x {off, 2:4, 2:2, 4:4, off}.
      - 04:05 deploy 6 device suite 739768 / 739768 passed; phone MPS nk tests 14 passed. MPS tune so far: fc2 3902
        30.745 -> 26.86 (from 1024 rows) / 26.61 ms (from 256) x0.88-0.89 (MLX 28 -> flips); fc2 1455 neutral
        (x0.99-1.00). Queued race4.sh (after rules + rows.sh): sweep4 = sweep3f minus the 31 losers' old rows, race
        qwattnc + qenc:fc2 (36 cells) then qlmattn (94 cells; ~45 min, resumable).
      - 04:06 research (MLX main steel_attention_nax.h + sdpa .cpp L239-430; llama.cpp ggml-metal-ops.cpp L3321-4262,
        PRs #30645 / #28439): MLX at hd 128 = BQ 64 / BK 32 / 4 sg (16 rows each), grid ceil(T/64) x 16, causal cut per
        THREADGROUP (every simdgroup runs the tile's full loop: chain = ceil(T/32), same as ours), K / V / Q direct from
        device each block, no barriers. llama.cpp: vec < 20 rows; 8x8 kernel when ceil(T/32)*H*DK < 8192 (T <= 96),
        else tensor Q 32 / C 64 / 8 sg cooperating on one matmul2d, blk pre-pass skips masked / mask-free blocks.
        Equal chains -> the gap is per-block cost or occupancy (16 TGs x 8 sg vs MLX 32 x 4: sg 4 tune was mixed).
        Next levers if KS loses: diagonal-only mask, GQA-packed KS (2 heads x key split, K / V read once).
      - 04:22 MPS tune done (10 shapes, 1004 s, 97 thermal waits): wins ONLY fc2 3902 (x0.88-0.89); 1455 rows
        neutral / worse (fc2 x0.99, qkv x1.02, o x1.06-1.09, proj2 x1.03), 383 / 229 neutral, fc1 3902 (GELU epilogue
        pass over a 4096-wide output) x1.09. -> epi_res_patch: f16.mps_gemm_epi 1 = residual GEMMs only, 2 = every
        bias GEMM. iphone-gpu rules applied: encoder:f16.mps_gemm_min_rows 2048 (was 0), encoder:f16.mps_gemm_epi 1,
        model.enc_weights nk (_why_ each). OPEN for L2 / L3: export.py builds the encoder without options -> the
        iPhone package still gets the [K, N] graph; needs a per-device encoder graph (+ .wt blobs) before L2.
      - 04:22 key-split attention (KS) DEAD: phone tests 48 passed, tune x1.17-1.38 slower at 64 / 88 / 98 / 122 / 134
        (every arm; tune stopped early). Real pattern in the losers: (pos + t) % 32 != 0 lose (125 1.34, 120 1.29,
        118 1.25), 128 wins -> the unaligned twin (guarded loads) is the cost. Research: llama.cpp pads n_kv to 256 so
        its FA kernels skip bounds checks (PR #16812 thread; unpadded = slower). Built f16.attn_pad_keys (pad_patch.py):
        the QK-norm / RoPE / KV-write kernel zeroes cache rows pos + t .. next 32 (extra threadgroups) when the cache
        holds them, the attention then runs its aligned twin (pad keys causally masked, 0 * 0 in P V). Test
        test_attention_qkv_pad_keys (cache starts NaN; pad on vs off; written rows equal; pad rows 0). qlmattn race
        cap = pos + t rounded to 256 (the model's cache holds rows past pos + t; MLX KVCache steps of 256). Mac tests
        64 passed; fix7.sh: deploy 7 -> phone tests -> tune pad on / off on 9 qlmattn shapes. Row sweep skipped.
      - 04:30 deploy 7 suite 739768 passed; phone tests 17 passed (pad on the tensor path). Pad tune: 125 x0.911, 120
        x0.912, 98 x0.928, 134 x0.907, 88 x0.928 (baseline twin x1.00) -> iphone-gpu rule f16.attn_pad_keys 1.
        Rest: 155 x0.901, 1167 x1.000 / 1872 x1.005 (neutral: one edge block in 37-59; already ~0.74 / 0.88 vs
        MLX), 128 (aligned: pad unused) x1.025 vs twin x1.047 = noise. 04:35 nn_patch Mac tests 273 passed; deploy 8.
      - 04:41 deploy 8 suite passed, phone 21 passed (mpskn). ABBA fc2 3902 with MPS: [K, N] 26.27 / [N, K] 26.44 /
        [N, K] 28.59 / [K, N] 29.28 ms (thermal drift up; means 27.8 vs 27.5) = same -> model.enc_weights rule
        REMOVED (kn default): the encoder MPS path runs on the existing [K, N] weights, export / package unchanged
        (L2 / L3 gap closed). rules_applied.flag -> race4 (qwattnc + qenc:fc2, then qlmattnc) next on the lock.
      - 04:43 o 3902 surprise: [K, N] 8.99 vs [N, K] 15.5 ms (drifting session) -> mpso tune queued: MPS epilogue on /
        off for o + fc2 at 2600 / 3902 rows (the rule routes o, a residual GEMM, to MPS from 2048 rows).
      - 04:43 research fc2 229 / 383 (1.07-1.08): MLX main matmul.cpp L1058 routes K >= 3 max(M, N) to NAX split-K
        (L736: 64x64, BK 256, 2x2 sg, partition 2048 -> 2 splits; swizzle 1) = 128 / 192 TGs, direct device loads, no
        threadgroup memory; bias in the reduce, residual + clip separate kernels (4 kernels and still faster). Ours:
        tensorTile picks 64x128 once >= 32 tiles -> 32 / 48 TGs on 6 cores, and our split-K is [N, K]-only. midm
        tune queued: 64x64 (64 / 96 TGs), small tile 32x64 / 32x128 up to 400 rows (128 / 192), BK 256.
      - 04:46 race4 chunk 0 (fixed harness, fair / fair): qwattnc 383 0.77, 1455 0.80, 3902 0.82 (wins); qwattnc 72
        STILL 1.14 (0.274 vs 0.240 ms), fc2 383 1.08, fc2 1455 1.008. Window 72 = one 72-key window: 16 TGs x 5 sg,
        tail block guarded (no cache to pad). Tooling first: saved the chain (prof/wattn72.lkm) -> prof-lokinfer run
        -d iphone-gpu queued after midm (per-kernel ms: concat vs attention).
      - 04:55 mpso (MPS epilogue on vs off, rotated, twin baseline): fc2 3902 MPS 26.19 vs off 30.17 ms (x1.152 off,
        +-0.015; est vs MLX 0.93 vs 1.08), fc2 2600 off x1.032; o 2600 off x0.935 (MPS LOSES on K 1024), o 3902 noise.
        -> mink_patch.py (f16.mps_gemm_epi_min_k; rule 4096 = fc2 only), applied after race4 + tunes (C++: no edits
        while race chunks import). race4 chunks 1-2: window losers only for single windows 70-104 rows (71 1.13, 72
        1.14, 103 1.26; 26 / 27 / 156 / 182 / 383+ win) = 16 TGs vs MLX's 32 -> wsg tune (attn_window_sg 4 / 2)
        queued; fc2 tune requeued with split-K arms (we split 2 on 64x128 = 64 TGs vs MLX 128): 64x64, split 4, both.
      - 05:05 qlmattnc (chained) first 18 cells: decode 0.27-0.41 (as unchained: 0.25-0.40), prefill 50 0.50, 90
        0.59, 146 0.80, 149 0.69, 225 0.63, 401 0.56, 1167 0.67, 1473 0.70, 1872 0.76, 2048 0.89 (MLX 90 rows 0.296 ->
        0.407 ms when serialized; ours 0.34 -> 0.241 with pad + cap rounding). FAIRNESS AUDIT (open, run when the
        phone is free): MLX's slice update copies the cache when a pending reader holds the old version -- both
        qlmattn and qlmattnc update ONE cache N times in one lazy graph, the model updates each layer's cache once
        (in place). At 19583 keys a copy ~80 MB (~0.8 ms of MLX's 2.2 ms per call; ours 0.76 -> still a win); check
        with per-call distinct caches on the MLX side (memory-capped) before recording. KernelBench qlmattnd (one
        cache per call) written; app rebuild after race4 (each chunk installs the app).
      - 05:15 race4 score so far: 60 / 67 measured won, 7 losers: window 103 1.26 / 72 1.14 / 71 1.13, lmattn 96
        1.08 / 92 1.03 (pads to 96: aligned kernel, 16 TGs x 6 live sg vs MLX 32 x 4), fc2 383 1.08 / 1455 1.008.
        lsg tune queued (f16.attn_tensor_sg_short 128:4 / 128:2 at 64-122 rows; 12-10 sg 4 gave 98 x0.971).
      - 05:37 race4 DONE (fixed harness, one pass): 114 / 125 measured won, 11 losers: lmattn 97 1.48 (outlier vs
        neighbours: pass 2), 508 1.12, 96 1.08, 88 1.03, 92 1.03, 515 1.02; window 103 1.26, 72 1.14, 71 1.13; fc2 383
        1.08, 1455 1.008. ks_revert.py written + dry-run (removes the dead key-split code; rides deploy 9). Next: the
        queued tunes (midm, wsg, prof, lsg) -> deploy 9 batch -> qlmattnd fairness audit -> LK_PASS 2 on the losers.
      - 05:45 wsg: window sg 4 / 2 do NOT fix 72 / 103 (72: sg 2 x0.978, sg 4 x1.089; 103: x0.95-0.96, still ~1.4 vs
        MLX warm) -> not the TG count. The window kernel lacks the GQA kernel's per-block savings (folded scale, lazy
        rescale + skip-O-rescale, pointer advance) -> win_patch.py: window V 64 / 128 (v80 / v208 / v240), compiled.
        d9.sh queued (after midm / wsg / lsg / prof): ks_revert + mink_patch + win_patch -> Mac tests -> deploy 9 ->
        phone tests -> window variant tune (7 shapes). MLX app rebuilt with qlmattnd (05:38).
      - 05:43 wsg final: sg 4 / 2 flat on 71 / 52 / 156 too (all within +-0.04); window losers now 103 1.48, 71 1.14,
        156 1.14, 72 1.14, 52 1.10 (est vs MLX) -> sg rule dropped (wsgrule_patch not applied); killed before 383 (a
        regression check for a rule that won't exist). Queue cut to <= 30 min parts (thermal: 80 waits / 55 min):
        midm (running) -> prof wattn72 -> d9 (window tune 6 shapes, 1455 dropped) -> lsg (3 loser shapes 96 / 92 / 88).
        midm 229: 64x64 x0.92 but dup baseline x1.02 +-0.12 (noise) and 229 already wins (0.93); 383 decides.
        Research (window step): FA4 lazy rescale tau = 8 (log2 256), strict > (arXiv 2603.05451; mlc.ai FA4 chapter)
        = win_patch's `rmax > m + 8`.
      - 05:46 LM attention 508 / 515 rows (1.12 / 1.02) research: MLX steel_attention_nax.h + sdpa dispatch (hd 128):
        BQ 64 / BK 32, 4 sg, one q head per TG, grid (NQ, H, B) in natural order (no longest-first), causal kb_lim per
        TG, rescale every block (no lazy skip), align_Q / align_K constants for tails. Ours at 508: sg 8 = 128-row TGs =
        4 x 16 heads = 64 TGs (MLX 128) and a 1:4 causal work spread across 4 blocks; the sg_short note only measured
        98-165 / >= 281 rows -> l508 tune (attn_tensor_sg_short 520:4 / 520:2) queued after the audit. Also queued:
        audit.sh (MLX only, one launch: qlmattnc vs qlmattnd on 96 / 508 / 88 prefill + 512 / 2048 decode).
        Queue: midm -> prof -> d9 -> lsg -> audit -> l508.
      - midm 383 (fc2, the loser): every arm loses or ties vs the current split 2 / 64x128 (64x64 x1.056, split 4
        x1.034, split 4 + 64x64 x1.064, bk 256 x0.999, dup baseline x0.994); est vs MLX 1.05. 0.42 ms per GEMM = ~7.7
        TFLOPS, near peak -> the gap is likely around the main loop (split reduce / epilogue), not the tile -> prof
        fc2_383 queued after prof wattn72 (scratchpad prof/mk_case.py: any qenc / qlm race case -> .lkm for prof-lokinfer).
      - 05:53 midm 1455: current config best (64x64 x1.068, split 4 x1.012, bk 256 x1.020; dup baselines 0.998 / 1.070 =
        noise ~7 %) -> no fc2 tile / split rule; 1455 is a noise-level tie, 383 the real fc2 loser (profile next).
      - 05:56 PROFILES (prof-lokinfer run -d iphone-gpu): wattn72 chain: attention 35 us / call (44 %, SOL 15 %, latency-bound),
        concat_cols 20 us / call (25 %, 45 GB/s: ONE scalar half per thread), GPU idle 32 %. fc2_383: GEMM 8.62 TF/s = 86 %
        of compute SOL, idle 11 % between the 8 dependent calls -> the GEMM body is near the ceiling; MLX's 5 % edge is
        the tail / inter-call gap. Research: MLX concatenate = copy_gpu_inplace gg2, one scalar element per thread,
        1024-thread groups (mlx copy.cpp / kernels/copy.h). -> cc_patch.py: concat_cols 8 halves (16-B) per thread
        when widths % 8 == 0 and all offsets 16-B aligned, scalar fallback (tests +3 shapes incl. scalar path). Chain:
        d9 -> [window variant rule + cc.go marker] -> cc.sh (patch, Mac test, deploy 10, phone test, window race) ->
        lsg -> audit -> l508.
      - 05:57 deploy 9 DONE (ks_revert + mink + win patches; Mac 144 passed, phone 379 passed). Window variant tune cut
        to 103 after one shape (thermal pace looked like 90 min; it was the earlier heat, the shape took 14 s): v80
        x0.993, v208 x0.999, v240 x0.979 -> still 1.37 vs MLX; no variant rule (one shape, 2 %). The window gap is not
        per-block softmax work. MLX side = hd 64, 103 rows = 2 q blocks x 16 heads (our sg-4 arm matched that: no gain).
      - 05:58 TOOL FIX: prof-lokinfer overhead / tune on a .lkm failed ("needs --inputs") -- the Rust side never sent
        inputs and engine.overhead passed None (fixed: cli.rs run_overhead(.., inputs), engine.py r.get("inputs"),
        legacy overhead.INPUTS). wattn72 overhead: busy 0.202 / call-of-4, start 0.067, gaps 0.001, tail 0.032 ms, 8
        dispatches, 2 CBs -> no inter-kernel gaps; concat ~1/3 of the busy time -> deploy 10 (concat) released 05:59.
      - 05:59 rule: encoder:f16.mps_gemm_epi_min_k 4096 (+ _why_): MPS epilogue only for fc2 (K 4096), o stays ours.
      - 06:00 DEPLOY 10 (vectorized concat_cols: 16-B copies, scalar fallback; Mac 6 + phone 6 passed) FLIPS (iphone_tune
        est vs sweep4 MLX): window 72 1.14 -> 0.90, 71 1.13 -> 0.90, 52 1.10 -> 0.87, 156 1.14 -> 0.96; 103 1.40 -> 1.13
        (still a loser); LM attn 96 0.87, 92 0.83, 508 1.12 -> 0.48, 515 1.02 -> 0.47; 88 1.07 (anomaly: ours 0.444 ms vs
        96's 0.351; MLX 88 = 96). lsg: attn_tensor_sg_short 128:2 -2.5 % on 96 / 92 / 88 (rule pending the re-race);
        l508: sg 520:4 / 520:2 flat or worse -> no rule.
      - 06:03 FAIRNESS AUDIT (MLX only, one launch): per-call caches (qlmattnd) vs shared (qlmattnc): prefill 96 0.390 vs
        0.414, 508 1.593 vs 1.634, 88 0.390 vs 0.413; DECODE 1:512 1.388 vs 2.433, 1:2048 3.854 vs 6.566 -> the shared
        cache made MLX copy it (slice-update with a pending reader); the model has one cache per layer -> qlmattnd is
        the faithful MLX side. iphone_cells: lmattn -> qlmattnd (94 cells); lm5 re-race of all 94 running (06:04).
      - 06:05 TOOL FIX 2: prof-lokinfer on .lkm with mutable inputs (KV caches < 1 MiB were sent as arrays: "input 5 is
        mutable") -> engine / collect bind the model's mutable inputs as device tensors; lkm targets read "_mutable"
        from the .npz (a loaded .lkm keeps no input types); scratchpad prof/mk_race.py writes it. lm88 / lm96 profiles
        queued after lm5. Window 103 next: two-phase short-window kernel (all QK, one softmax, all PV; window <= 128
        keys in registers: no online rescale chain); research: two-pass when the KV fits on chip (StreamKL 2606.20005).
      - 06:20 lm5 chunk 1 / 3 (40 lmattn cells vs qlmattnd, 931 s): 34 / 36 won; losers prefill 120 1.061, 125 1.056 (122
        1.49 = one noisy row: ours 0.665 vs 0.47 neighbours); decode holds vs the faithful MLX: 1:19583 0.994, 1:16384
        0.986, 1:8192 0.943 (both ~DRAM bound: 80 MB KV / 0.76 ms = 105 GB/s); 88 now < 0.89 (the 1.07 was vs the
        shared-cache ref). 118-134 band ~1.0 = 128-row TGs (sg 8: 16-32 TGs) -> l120 tune (sg_short 160:4 / 160:2,
        ref lm5) queued after w2 + lm5. win2_patch.py compiled on a scratch copy (metal rc 0) -> deploy 11 queued.
      - 06:39 STOPPED by the user: lm5 re-race killed mid chunk 2 (chunk 1 rows kept in scratchpad iph3/lm5.jsonl),
        lm88 / lm96 profiles, deploy 11 (win2_patch NOT applied) and the l120 tune never ran; crons / monitors /
        caffeinate stopped. Tree = deploy 10 state + rules (mps_gemm_epi_min_k) + tool fixes, uncommitted.
      - 09:18 RESUMED (user: "work faster"; 0 agents today). Merged count of all saved race rows (official sweep
        overlaid by sweep3f / sweep4 / lm5): 649 / 777 won, 128 losers; 107 are LM GEMMs (down 37, qkv 35, o 22, emb 9,
        gateup 4) at 88-500 rows -> THE lever. Deploy 11 (two-phase window, win2_patch) applied + Mac 92 passed;
        phone deploy BLOCKED: iPhone on Wi-Fi (localNetwork), needs USB. M2 Max has no NAX -> GEMM work needs the phone.
        Source diff vs MLX's NAX GEMM (gemm_nax.h / nax.h / matmul.cpp:207): phone = 128x128 bk 512 4x4 sg, relaxed,
        same 16x32x16 matmul2d; ours differs in the epilogue (runtime flags + scalar stores) and the K-loop barrier test
      - 09:22 USB back; deploy 11 OK (phone 78 passed). Window tune (22 s): two-phase 304 = x0.934 at 103 rows -> est
        1.054 vs MLX (not flipped; 52 / 72 / 156 win either way). LM attention sg_short 160:2: 120 x0.95 (est 0.975), 125
        x0.90 (0.845), 134 worse -> rule '130:2' confirming (8 rounds). LM GEMM options (g1): 128x128 x1.17-1.25, MPS
        x1.12-1.33, 64x64 x0.96-1.00 -> qkv gap 1.07-1.12 is real. Next: f16.tensor_v4 (half4 fragment loads + half4
        full-tile epilogue; MLX stores whole fragments, ours 8 scalar stores with runtime flags) -> deploy 12 + tune
      - 09:45 deploy 13 (f16.tensor_v4 kernel: half4 fragment loads + half4 full-tile epilogue; f16.tensor_v4_max_k; phone
        256 passed) + iPhone rules: f16.tensor_tile 64x64, tensor_v4 (K <= 2048), attn_tensor_sg_short 130:2. Loser re-race
        (run_iphone.py LK_ONLY=<list>, new; scratchpad iph5/race5.jsonl) part 00: 12 / 30 FLIPPED (lmattn 88 / 120 / 122,
        window 71 / 72, proj2 131 / 229, proj1 1455, scatter, emb 356 / 387 / 452); still losing: encoder o / proj1 26-32
        (1.20-1.33, ~40 GB/s: launch-bound -> split-K tune queued), window 103 1.13, fc2 383 1.14, down 118 / 120 1.14-1.21.
        30-min check: 12 flips vs 25 target -> behind; parts 01-03 (LM GEMMs) running back to back.
        iPhone counters tool: xctrace --recording-options has no counter-set choice, but the Metal System Trace template
        stores counterprofile; prof-lokinfer trace now takes '<template path>+<instrument>' (Rust metal.rs); templates with
        counterprofile 1 / 2 / 3 (generated from Xcode's) being tried on the phone (gpu-counter values recorded on the Mac)
      - 10:00 PAUSED: user took the iPhone (phone jobs killed, /tmp/lokinfer-phone-disabled). Loser re-race parts
        00-02: 28 / 94 flipped (part 03 cut mid-run). iPhone counters DONE: `prof-lokinfer trace -t limiters` (31 counters,
        no GUI) + `trace mlx:<case>` (MLX's kernel, built, not yet run). Next on resume: part 03 + noisy 6 re-race
        (losers5_03 / _04), encoder 26-32 split-K tune (g6), LM down thin 2-64 + split-K tune (g7), MLX vs ours
        limiters on qkv 150; MLX down = 64x64 BK 256 split 2048 + 1024 -> add BK 256 split-K twins
      - 10:56 RESUMED (phone back on USB). Queue r1: part 03 race -> g7 LM down tune -> g6 encoder split-K tune -> g8
        (noisy 6 re-race + MLX / ours limiters traces on qkv 150). New tool `prof-lokinfer kcompare A B` (ours vs MLX
        counters side by side + verdicts from kcompare_rules.json; docs: prof-lokinfer.md ext 8). BK 256 split-K twins
        compile-checked (iOS metal), applied between phone jobs
      - 11:12 12-min stall fixed (MLX baseline app left installed under LokiHost's bundle id; wait_nominal now
        reinstalls LokiHost on a failed launch). BK 256 split-K applied (Mac 256 passed), deploy 14 done; queue r2:
        phone test -> part 03 race -> g9 LM down tune (thin 2-64 / splitk 2 / splitk 2 + bk 256) -> g6 -> g8
      - 11:27 part 03: 5 / 32 flipped (~682 / 777). g9: LM down 97-120 rows: thin 2-64 (tensor path above 64 rows)
        est 0.91-0.93 vs MLX (flips); BK 256 split-K no gain (0.96-1.0). qkv 385 / 387 / 414 = our cliff (8.2 ms vs
        6.9 at 424 rows) -> g10 tile tune; LM o 387-495 (1.01-1.05) -> g11. PAUSED 11:26: phone in use (host in
        background, tune hung). Resume = r3.sh: g12 (LM thin 2-64 on qkv / o / gateup 70-120) -> g10 -> g11 -> g6 -> g8
      - 11:33 g12: no global thin range works (qkv / o: thin wins at 70 / 120, tensor wins at 96 (0.87-0.90); gateup
        needs thin (tensor 3x); down: tensor wins 97-120). -> new rows rules f16.tensor_thin_rows (K <= 2048) /
        _rows_bigk (K > 2048 = LM down). Queue r4: g10 -> patch + Mac test -> deploy 15 -> phone test -> g13 rules
        tune (qkv / o 88-103, down 88-127) -> g11 -> g6 -> g8
      - 11:46 deploy 15 (thin_rows rules; Mac 512 + phone tests passed). Rules set (iphone-gpu): f16.tensor_thin_rows
        "rows<=92:on; rows<=97:off; *:on" (qkv / o 96: 0.90x), f16.tensor_thin_rows_bigk "rows<=92:on; *:off" (down
        98-127: 0.80-0.89x). g10: qkv 385-414 "cliff" was noise (6.4 ms now, est 1.03-1.05; no tile arm helps). g11: LM
        o 387-495 no tile arm helps (est 0.96-1.02; 412 est 1.25 = recheck). Race of the 13 affected cells (r5) queued
        after g6 / g8
      - 12:06 batched method (user: 7x too slow -> fixed): rules set encoder:f16.tensor_splitk_max_rows 64 (enc o / proj1
        26-32: 0.69-0.81x); j1 = down tune 148-478 (tile 64x128 only 3-6 %, split-K arms flat -> needs a kernel change;
        kcompare down 312 ours vs MLX queued as k1) + race of 74 non-down losers: chunk 1 = 13 / 32 flipped (down
        96-125 0.67-0.99, o / qkv 96, enc o 27, proj1 26, window 103, decode attn 125). kcompare template fixed (shader
        profiler on; the generated template recorded 0 counters)
      - 12:15 PACE CHECK: 13 flips in 30 min (target 25) -> behind. Bottleneck: races ~12 s / cell (MLX app swaps) and
        families that rules don't move. Change: wide multi-arm tunes queued behind the race (t2: LM qkv / o mid + down
        200 / 312 x swizzle 0 / 1 / 2, tile 64x128, v4 off; t3: encoder o / fc2 / proj2 / qkv x split-K / swizzle / tile);
        noise-level cells (0.98-1.03: qemb, o 401, qkv 226) moved last
      - 12:18 loser race done: 28 / 68 flipped (~695 / 777). Chunk 2 ran hot (638 s): qkv 414 1.75, o 452 / 476 1.5-1.6 = heat outliers, re-race
      - 12:35 rules exhausted on LM qkv 146-200 / o 324-444 (swizzle / tile / v4 flat) and down 148-478 (split-K arms
        flat, 64x128 3-6 %). Kernel change from MLX's split-K source: f16.tensor_splitk_grid1d (1D partition-major grid
        + float4 partial stores), deploy 16 + down tune queued (r6). kcompare counters empty -> repro queued (k2)
      - 12:45 deploy 16 done; f16.tensor_splitk_grid1d = 1 set (iphone-gpu): LM down 148-478 0.90-0.96x. kcompare fix:
        template written by plistlib (xctemplate_limiters.py; the Rust plist crate's file recorded 0 counter rows).
        PACE 12:15-12:45: 15 flips (target 25) -> confirmation races now go first (race of 37 down cells started
        12:45), tile combo tune (g15) and kcompare (k3) after
      - 12:55 RECOUNT against bench/l1/iphone_cells.py (775 cells; all saved rows, median per case, latest file wins):
        555 / 775 won, 167 lost, 53 unmeasured (qlmattnd, the new decode-attention case). Speedup vs MLX min 0.48 / avg
        1.24 / geomean 1.18 / max 3.17. The earlier "~695 / 777" was wrong (counted from loser files only; missed old
        pre-fix losers never re-raced). Queued r8: race of all 191 losers + unmeasured (non-down) after the down race
      - 13:02 down race (37): 16 won. ONE count from now on (user: pace and status numbers must be the same):
        scratchpad l1count.py -> 563 / 775 won, 159 lost, 53 unmeasured; speedup min 0.48 / avg 1.24 / geomean 1.19 /
        max 3.17; pace = its snapshot delta (+8 since 12:55)
      - 13:18 l1count: 630 / 775 won, 123 lost, 22 unmeasured; speedup min 0.48 / avg 1.28 / geomean 1.22 / max 3.57; pace +75 since 12:55 (big re-race of old losers, 3 / 6 chunks)
      - 13:40 l1count: 683 / 775 won, 92 lost, 0 unmeasured; speedup min 0.49 / avg 1.30 / geomean 1.25 / max 3.57. Big re-race done; next: re-race of the 23 cells >= 1.15 (heat suspects), down tile combo (g15), kcompare (k3)
      - 13:46 l1count: 695 / 775 won, 80 lost; speedup min 0.60 / avg 1.31 / geomean 1.26 / max 3.57 (heat re-race r9: +12). Running: g15 down tile combo, then k3 kcompare
      - 13:48 pace check: 695 / 775 won, +65 / 30 min (target 25); queued r10 = re-race of all 80 losers after k3 so the phone stays busy
      - 13:51 g15: bigger tiles lose on LM down; 4-way split-K 0.95-0.98 -> f16.tensor_splitk *:4 (encoder override keeps *:2); r10 races with it
      - 14:05 k3 kcompare down 312: still 0 limiter counters (only 'RT Unit Active'); template fields match the working hand template -> k4 (after r10) isolates template vs attach / binary. r10 (80 losers) running since 14:04
      - 14:13 l1count: 706 / 775 won, 69 lost (r10 chunk 0: +11). LokiDictation load fix: CMake package embed list lacked prefill_tok.gpu.skel (since S10)
      - 14:16 l1count: 726 / 775 won, 49 lost (r10 chunk 1: +20, LM down 4-way split-K); pace +31 / 29 min
      - 14:19 pace check: 726 / 775 won, +31 / 30 min (target 25); r10 last chunk running, then k4 counters test
      - 14:22 r10 done: 729 / 775 won, 46 lost (r10 total +34). Left: LM qkv / o (K 2048) 1.03-1.16, LM down, emb 1.00-1.03, encoder 1455. Next: k4 counters test, k5 kcompare qkv 226
      - 14:30 iPhone limiter counters never worked (the 'working' trace was a Mac trace; the template's counter profile is tied to the Mac GPU). Needs a template saved in Instruments with the iPhone selected. g16 = wide qkv / o tune (mpp, bk256, fast, vb, naxr) running
      - 14:50 g16: no qkv / o option closes the gap (best 1.01-1.11). iPhone counters root cause: A20 + Instruments 27.2 expose only 'RT Unit Active' via xctrace (any counter set); per-GPU profile numbers + dead 2nd instrument fixed in the tool. Next: gpudebug profile run on a LokiHost capture (needs Xcode showing the iPhone). r11 re-race of the 46 losers running
      - 14:48 pace check: 729 / 775 won, +0 / 26 min (target 25). Bottleneck: the 46 left are structural (qkv / o 1.01-1.16, down 1.00-1.07, emb 1.00-1.03) and ~20 min of phone time went to the counter root-cause. Acting: r11 re-race (noise-level cells), then g17 = LM down split-K 8 / BK 256 tune; qkv / o wait for gpudebug counters
      - 14:52 r11 chunk 0: 738 / 775 won, 37 lost (+9)
      - 15:20 user: REMOVED the iPhone counter tooling (kcompare, limiters template, trace mlx:, kcompare_rules.json, xctemplate_limiters.py, their docs). It never recorded iPhone counters (A20 + Instruments 27.2 via xctrace: 1 counter). g17 (down split-K 8 / BK 256): no gain. r12 re-race of the 37 losers running
      - 15:16 r12 chunk 0: 747 / 775 won, 28 lost (+9). LokiHost now reports MTLDevice.counterSets (in-app counter route; query after r12)
      - 15:19 A20 GPU answer (MTLDevice.counterSets via LokiHost): only {timestamp: [GPUTimestamp]}, sampling at stage boundaries only (no dispatch / draw). No limiter / occupancy counters for apps; xctrace gives 1 counter; gpudebug needs the Xcode GUI. => iPhone hardware counters are NOT reachable from the terminal on this Xcode / iOS. Pace check 15:19: 747 / 775 won, +9 / 26 min. r13 re-race of the 28 losers running (qkv 174 / 200 / 263 1.5x = heat suspects)
      - 15:25 r13 done: 752 / 775 won, 23 lost (+5). r14 re-race of the 23 running
      - 15:32 r14 done: 755 / 775 won, 20 lost (+3). Left: LM qkv 10 (1.03-1.39), encoder 1455 x4 + 383 fc2 + 32 o, LM o 401 / 414, down 90 / 200. r15 running
      - 15:43 r15 +0 (re-races exhausted -> kernel changes). g18 encoder losers x {mpp, bk256, fast, vb, naxr, 64x128}: no arm
        flips 1455 fc2 / proj2 / qkv (best 1.007-1.07 vs MLX), 383 fc2 noisy (1.11-1.43). g19 fc2 383 / 229 / 1455 x
        split-K up to 4096 rows (2 / 4), mpp, bk256: 383 1.085-1.10 all arms, 1455 split-K 2 1.025 (best, still loses).
      - 15:46 lk_f16_rmsnorm_v4 (MLX RMS_N_READS = 4 shape: half4 loads, threads = cols / 4) for the workspace rmsnorm of
        rmsnorm + GEMM (f16.rmsnorm_v4). Mac tests 128 passed (tolerance + 2 half ulps of h: other x^2 sum order),
        rmsnorm suite 3248 passed. Queued g20 (deploy, phone tests, tune 9 LM qkv losers + 3 gateup) and g21 (encoder
        1455 / 383 x f16.tensor_swizzle 0 / 2 / 3 and 128x128 tile: our K loop matches MLX gemm_nax.h line by line,
        MLX picks 128x128 bk512 swizzle 1 on the phone, our 128x128 loses to our 64x64 -> look at the launch)
        Search online first: MLX mlx/backend/metal/matmul.cpp steel_matmul_regular_axpby_nax, kernels/steel/gemm/gemm_nax.h + nax.h (read 15:45).
      - 15:48 PACE: 755 / 775 won, 20 lost (+8 / 30 min, target 25). g20: rmsnorm_v4 LOSES (qkv 151 1.024 -> 1.038, 200 1.050
        -> 1.070) -> tune cut, option stays off. Bottleneck: the 20 left are real kernel gaps (re-races +0); g21 (encoder
        launch swizzle / 128x128) running, g22 (encoder o 32 split-K / [N, K]) queued.
      - 15:53 g21: swizzle 0 / 2 / 3 and 128x128 flip nothing (1455 qkv 1.016-1.02, proj2 1.068, 383 fc2 1.09; 128x128
        +5-12 % worse; fc2 1455 baseline noisy 1.55-1.71). Launch is not the gap. g22 running, g23 (LM swizzle / tile) queued.
      - 16:05 g22 died (32x128 arm needs small_k64 off) -> g22b requeued. g23 LM swizzle: no flip (151 1.011-1.014, 200
        1.05-1.06; 174 heat-noisy 1.06-1.45). rmsnorm_v4 REMOVED (lost). NEW f16.rms_gemm_epi = "<lo>-<hi>" rows:
        lk_f16_rstd (lk_f16_rmsnorm's sum order, float rstd per row) + lk_f16t_rmsgemm_nax (gamma on the A fragment loads,
        rstd on the output rows, half4 stores): no normalized [M, K] workspace write / read. Apple10 only (NAX lane
        layout; the Mac falls back, 192 passed). g24 = deploy + phone test + tune on the 9 LM qkv losers (after g22b).
        Search online first: FlashNorm arXiv 2407.09577; pytorch.org/blog/towards-free-normalization-fusing-normalization-into-gemm-and-attention-kernels (read 16:00).
      - 16:00 g23 rest: LM down 90 est 0.81-0.90 and down 200 0.99 now (were losers in r15), o 414 1.00, qkv 401 1.06-1.08,
        1167 1.10-1.12, o 401 1.35 (heat); swizzle 0 / 2 and 128x128 flip nothing. Pace +0 / 27 min -> r16 confirmation race
        (down 90 / 200, o 414 / 401, enc o 1455, qkv 151) moved ahead of g24 (rms_gemm_epi deploy).
      - 16:01 r16: 756 / 775 won, 19 lost (+1: enc o 1455 0.989). Still losing by < 2 %: o 401 1.001, o 414 1.004, qkv 151
        1.016, down 200 1.023; down 90 1.065 (tune said 0.87: the tune's est is not a race). g22b: enc o 32 rows on the
        32x128 small tile x0.78 (0.35 vs 0.43-0.46 ms, est 1.12) -> g25 small-row tile tune queued after g24.
      - 16:12 WORST FIRST (user). Worst = qkv 387 1.72 (the min 0.58). g24: rms_gemm_epi loses 8 / 9 qkv (x1.03-1.09), wins
        only 1167 (1.12 -> 1.06). g26 isolation: 387 = 6.48 ms now (MLX 6.2; same kernels as 384 / 386: 5.67 / 6.34),
        while 388 ran 11.3 -> 8.0 ms in the same session = a TRANSIENT GPU slowdown (+70 %, decaying over ~1 min) hits a
        random case, not a 387 bug. 387's 1.72 / 1.95 races were transients. g25 encoder 26-103-row o / qkv: baseline
        arms disagree by up to 25 % (0.34 vs 0.44 ms chains) -> noise, no rule. r17 re-race of qkv 387 / 200 / 174 +
        emb 508 queued. Tool TODO: the race must re-run a pair whose ours / mlx time jumps vs its repeat (transients).
      - 16:20 COUNT CORRECTED: my scratch counter scored rows where a side ran "serious" (throttled); run_iphone.score
        never did. Same rule now in both -> 731 / 775 won, 39 lost, 5 unmeasured, min 0.56 (qkv 387's 1.72 was such a
        row; worst now gateup 134 1.80, enc o 32 1.48, emb 220 1.43, qkv 225 1.36, down 394 1.29). The 755 reported
        since 15:32 was inflated by 24. Tool fix (bench/l1/run_iphone.py): transient guard -- a losing pair > 15 % above
        that side's best earlier time is marked "suspect" and re-raced once at the end; suspect rows score only without
        a clean row. r18 = all 44 non-won cells, worst first, guard on (after r17).
      - 16:18 PACE: 732 / 775 won, 38 lost, 5 unmeasured (pace -23 / 30 min = the 16:20 correction of the inflated 755,
        not new losses). r17: qkv 387 / 200 / 174 = 1.07 / 1.07 / 1.10 in clean races (real gaps), emb 508 flipped.
        Bottleneck: LM qkv family (13 losers) needs a kernel fix -> g27 splits its time (GEMM only / rmsnorm only, new
        race cases qlmg / qlmr) after r18 (all 44 non-won cells, worst first, transient guard).
      - 16:21 r18 chunk 0 (32 cells): 746 / 775 won, 29 lost. Guard made SYMMETRIC (an MLX-side transient fakes a win:
        down 200 MLX 8.47 vs 5.3 ms, qkv 174 MLX 4.70 vs 2.86): both marked suspect (mark_suspects on r18), re-raced in r19
        before g27. Real losers confirmed: qkv 149 / 151 / 200 / 401 1.04-1.08, down 90 1.09, enc fc2 383 1.12,
        enc 1455 fc2 / proj2 / qkv 1.06-1.09, proj2 3902 1.09, gateup 2048 1.11.
      - 16:27 r18 done: 747 / 775 won, 28 lost, 0 unmeasured, min 0.66. run_iphone fix: the guard's re-race never ran (re-race
        cases appended inside the last chunk's range) -> the loop now advances by what it ran, chunk counter for order /
        logs. Worst: gateup 414 1.51 (ours 30.4 vs 17.8 ms earlier: transient), qkv 225 1.36 (only throttled rows),
        gateup 244 1.35 (suspect) -> r19 (3 suspects) + r20 (gateup 414 / 2048, qkv 225), g27 split between them.
      - 16:32 r19 / r20: gateup 244 0.97 / 414 0.96 / 2048 0.87 flipped (transients), down 200 1.02 + qkv 174 1.11 real
        (the 2 MLX-transient fake wins). 748 / 775 won, 27 lost, min 0.88 (worst qkv 1167 1.14). No kernel regression:
        ours best clean time per cell before vs after the 15:46 deploys, 24 cells: 23 within +-1 % or faster (down 382
        -11 %), enc qkv 1455 +3.7 % (re-racing). g27 qkv split (same session): 200 rows full 3.59 / GEMM only 3.51 /
        rmsnorm only 0.26 ms vs MLX full 3.41; 387 rows 6.52 / 6.28 / 0.42 vs 6.08 -> OUR GEMM ALONE is slower than
        MLX's rmsnorm + GEMM: the gap is the [N, K] tensor GEMM, not the norm. Set f16.rms_gemm_epi 1024-100000 (1167
        est 1.12 -> 1.06); r21 races it. g28: cooperative MPP tiles (tessl: 128x64 x 4 simdgroups for wide shapes) on
        6 LM qkv losers.
        Search online first: tessl (docs.rs/crate/tessl) MPP tiles; Apple Metal Performance Primitives Programming Guide;
        Rigel arXiv 2606.12765 (matmul2d on M4 Max ~46 % of fp16 ALU roofline).
      - 16:37 r21: qkv 1167 with rms_gemm_epi 18.30 -> 17.46 ms (-4.6 %, still 1.09), enc qkv 1455 8.03 (no regression),
        qkv 225 1.009. g28 cooperative MPP tiles (128x64 / 64x128 / 128x128 / 64x64, sg 4, bk 64 / 128) LOSE on every LM
        qkv shape (+5 % .. +130 %) -> dead. g29: relaxed-precision matmul2d (naxr; MLX passes relaxed = true) and v4 off
        on qkv 174 / 200 / 387 / 414, enc fc2 383, down 90.
      - 16:40 g29: naxr (relaxed matmul2d) LM qkv x1.014-1.023 (worse), enc fc2 383 x0.945 (better), down 90 x1.09; v4 off
        down 90 x0.977-0.98 (borderline). MLX compiles -fno-fast-math (= safe, like ours) but keeps fp contraction on
        (ours: contract(off) in f16_tensor.metal; affects only the epilogue: parked). g30: naxr over 10 encoder GEMM
        cells (losers + winners) for an encoder-scoped rule; relaxed precision needs an accuracy check before any rule.
      - 16:50 GOAL RESTATED (user): push the speedup vs MLX UP (min first, then avg), not squeeze cells past 1.0; report
        speedups (higher = better). g30: naxr only helps enc fc2 383 (x0.95), neutral / worse elsewhere. prof-lokinfer
        metal regs fails on the A20 (air-tt, every applegpu arch: NAX / MPP kernels) -> tool gap noted. NEW
        f16.tensor_v4_k64: the v4 tiles with 64-deep K steps (KK 4); Mac 192 passed (fallback); g31 = deploy + phone test
        + tune on the lowest LM GEMM cells (qkv 149-414, o 354-478).
      - 16:55 PACE 748 / 775 (+2 / 27 min). v4_k64 (64-deep K) LOSES (qkv 149 / 174 / 200 x1.016-1.053, others x1.00-1.007)
        -> dropped. Tool finding: Apple's offline compiler (metal-tt / air-tt) CANNOT compile MPP cooperative-tensor code
        ("unsupported deferred-static-alloca-size": sizes resolve at pipeline creation), so `prof-lokinfer metal regs` /
        `lines` can never show NAX kernels; `metal --iphone native` DOES pull the device-compiled g19p binary (64x64 v4
        87856 B of compute code vs 128x128 48096 B), but applegpu cannot decode the g19 ISA. Hypothesis from the
        structure: ours keeps aligned + edge K loops and a runtime epilogue (bias / GELU / residual / clamp flags) in one
        kernel, MLX specializes them with function constants -> g32: tensor_fast (specialized, no epilogue) on full-tile
        qkv 256 / 384 / 512 with 64x64 / 64x128 / 128x128.
      - 17:00 g32 CONFIRMS: specialized tensor_fast vs the general kernel on full-tile qkv: 384 rows 64x64 x0.966, 64x128
        x0.957, 128x128 5.56 vs 6.06 ms (-8 %); 512 rows x0.976 / x0.971 / -8 %. NEW lk_f16t_gemm_naxm (f16.tensor_fastm):
        the same specialization for ANY M (MLX gemm_nax.h align_M = false): full row tiles run the nested K loop, the edge
        tile the guarded loop, half4 stores with a row check, no epilogue; Mac 192 passed (fallback). g33 = deploy + phone
        test + tune on 10 LM qkv losers x {64x64, 64x128, 128x128}. Next if it wins: the residual-epilogue twin (LM o /
        down) and the encoder [K, N] twins.
        Search online first: MLX steel/gemm/gemm_nax.h + kernels/steel_gemm_fused_nax.h (function constants align_M / N /
        K, epilogue variants).
      - 17:10 g33: phone tests 192 passed; fastm tune (est vs current): 64x128 tile 387 / 401 / 414 / 515 rows x0.933 /
        0.929 / 0.931 / 0.950; 64x64 200 x0.980; 146-174 / 225 x1.00-1.05 (no gain). Rule f16.tensor_fastm 1 +
        f16.tensor_fastm_rows 380-100000 + f16.tensor_fastm_tile 64x128 (new options) -> r22 = deploy + tests (256
        passed) + race of the 18 LM qkv cells 382-515. Worst cell enc fc2 383 (0.89x): MLX runs x @ W^T (transposed B,
        specialized) + bias in addmm, residual separate; ours = [K, N] general kernel + split-K 2. NEW epilogue / [K, N]
        twins lk_f16t_gemm_naxm_<tile>_<nt|nn>_e<bits> (bias 1, res 2, GELU 4, clamp 8; f16.tensor_fastm_epi),
        test_gemm_tensor_fastm_epi (Mac 18 passed, fallback). g34 = deploy + phone tests + tune on enc fc2 383 / 1455,
        proj2 1455 / 3902, qkv 1455, LM o 354-478 (split-K off on the encoder arms).
        Search online first: done (MLX addmm: bias via the fused NAX GEMM's C source, residual a separate add; MLX
        issue #2585 GEMM-with-bias fusion).
      - 17:20 r22 (fastm rule): our LM qkv times down on all 18 cells 382-515; 385 / 387 / 394 / 401 / 412 / 414 / 515
        flipped (0.94-0.98); r23 re-race: 424 won, 382 / 442 / 444 lose by 1.2-2.1 % (MLX faster than its earlier rows).
        g34 phone tests 338 passed (epilogue / [K, N] twins). g34b encoder (64x128, split-K off): fc2 383 x0.915, proj2
        3902 / 1455 x0.937, qkv 1455 x0.928, fc2 1455 x0.959 -> encoder:f16.tensor_fastm_epi 1 + encoder split-K off
        from 380 rows. g34c LM o (residual twin): 401 / 414 x0.925 / 0.917, 424 x0.98, 478 x0.96, 354 / 382 x1.03 ->
        f16.tensor_fastm_epi now takes a rows range, LM "400-100000". NEW lk_f16t_rmsgemm_nax_<tile>_s (specialized
        rmsnorm+GEMM, f16.rms_gemm_epi_spec / _tile; Mac 192 passed). q36 = deploy + phone test + tune (LM qkv 149-1167,
        442 / 444 / 382) then r24 race (encoder 380+ rows x 7 ops, LM o 401-478). Tooling: tune arms now resolve
        encoder:-scoped keys; chained "while pgrep -f" waiters deadlocked (replaced by one sequential queue script).
        Search online first: done (MLX addmm / align_M specialization; FlashNorm for the rms twin).
      - 17:20 PACE 749 / 775 won, +1 / 31 min (target 25); min 0.89x / avg 1.33x. Bottleneck: winning rules waited behind
        a 10-min tune -> queue reordered (q37): phone tests, r24 race (encoder 380+ x 7 ops + LM o), then the rms tune.
      - 17:30 r24: 752 / 775 won, min 0.87x / avg 1.33x. enc fc2 383 (the worst, 0.89x) now 1.016x faster than MLX;
        enc o / fc1 / proj1 383-1455 + LM o 401-515 win (0.74-0.99 ours / MLX). 3902-row proj2 / proj1 / fc1 lose
        (1.14 / 1.07 / 1.05, phone heating) -> g36 A/B fastm_epi on / off / tiles at 1455-3902 rows after the rms tune.
      - 17:40 g35: specialized rms+GEMM wins only at 1167 (x0.953, 64x128) -> rule f16.rms_gemm_epi_spec 1 + _tile 64x128
        (applies >= 1024 rows); below 1024 x1.03-1.10 (off). g36: at 3902 rows fastm_epi ON is 5-7 % faster than off (est
        vs MLX proj2 0.93 / proj1 0.85 / fc1 0.94) -> r24's 3902 losses = heat (min 0.89 -> 0.87 recorded: user "you need
        to go up, not down"). Race tool: REGRESSION GUARD (a cell > 2 % below its best clean ratio is re-raced after a
        60 s cool-down before it counts). NEW f16.tensor_fastm_shift: the specialized kernel's edge row tile shifts its
        partial simdgroups up to rows [M - 32, M) and runs the unguarded loop (CuTe predication doc: no per-step
        predicates; our thin GEMM's shift); Mac 496 passed. Queue q38: r25 (3902 + qkv 1024+) -> deploy -> phone tests
        -> g37 shift tune -> r26 race of ALL losers (~6 min; from now on after every change).
        Search online first: done (CUTLASS CuTe predication, tile remainder handling).
      - 17:50 r25: enc proj2 / proj1 / fc1 3902 flipped (0.99 / 0.87 / 0.86) -> min 0.87 -> 0.90; but the rms spec rule
        (set from qkv 1167 alone) broke 3 winners (qkv 1473 / 1872 / 2048 1.01-1.04): 751 / 775. Rule REVERTED; r27
        re-race. User: "running test suites A and B and getting C red" -> new rule: every rule change races its FULL
        blast radius (scratchpad affected.py scope / ops / rows). Audit: qkv 380+ (23) and enc 380+ (21) fully raced,
        LM o 400+ only 8 / 19 -> r28 races all 19. Then the wide tune (all losers x shift / tile / split-K levers) and
        g39 (LM down vs MLX's split-K: 2 parts, 128x128; MLX matmul.cpp: phone = 128x128 bk 512 wm 4 wn 4, split-K NAX
        when K >= 3 max(M, N) or max(M, N) <= 1024 and K > 2 max). NEW f16.tensor_sk_shift (edge-row shift in the
        split-K kernel; Mac 668 passed; phone tests 960 passed incl. fastm shift).
      - 17:55 PACE 755 / 775 won, 20 lost, +6 / 29 min (target 25); min 0.90x / avg 1.33x. Rows of the reverted rms rule
        voided (fix forward, no re-race; details doc "Iterate fast on the last losers"). Bottleneck: one experiment per
        deploy -> the wide tune (all 19 GEMM losers x 5 levers) runs right after r28 (LM o 400+ blast radius), then g39.
      - 18:02 L1 iPhone 756 / 775 won, 19 lost | min 0.90 / avg 1.33 / geomean 1.28 / max 3.57 (LM o 400+ rule restored with
        its 17:48 rows; r28's interrupted guard rows void). Dead: weight-reuse swizzle on 3-row-tile qkv (x1.03-1.05).
        MLX gemm_nax.h / nax.h read (web): same matmul2d (16, 32, 16), same per-call accumulator copy, same lane layout,
        device loads, 1 barrier per BK -> only difference left: the per-K-step `volatile int compiler_barrier`. NEW
        f16.tensor_fastm_vb (naxm _vb twins) + f16.tensor_sk_vb (split-K _g1d_vb): phone tests 192 passed; g41 = VB
        tune on LM qkv 127-442 (largest family), q44 = deploy sk_vb + g42 tune on LM down.
        Search online first: done (MLX steel/gemm/nax.h + gemm_nax.h + matmul.cpp tile choice: phone 128x128 bk 512).
      - 18:20 g43 (LM down split-K) + g44 (LM qkv fastm) show ONE pattern: the shifted unguarded edge tile wins when the
        edge row tile is >= half full (M % 64 >= 32: down 165 / 226 / 244 x0.96 / 0.95 / 0.96, qkv 174 / 225 / 382 x0.90 /
        0.94 / 0.86), loses on thin edges (8-30 rows: down 200 / 394 / 478, qkv 146-151 / 200, x1.01-1.07). New option
        values: f16.tensor_fastm_shift / f16.tensor_sk_shift "half", f16.tensor_sk_spec "shift" (nested loop only on
        shifted grids); rules generate:-scoped (LM graph; race / tune tools now resolve generate: keys). q46 = deploy +
        tests + r30 race of the FULL blast radius (97 LM qkv / o 400+ / down cells with M % 64 >= 32); keep only if no
        cell drops. Search online first: done (MLX gemm_nax.h edge handling: MLX guards its edge tile per load).
      - 18:25 qemb 508 (1.03): MLX gather_front = 2 halves / thread, ~1024-thread groups (ours 8 halves, 128 x 2) ->
        new f16.embedding_vec "VECxTG" (1 / 2 / 4 / 8 / 16 halves; Mac 30 tests pass); g46 = deploy + phone test + tune on
        5 qemb cells after g45 (LM o < 400 shifted epilogue). Search online first: done (MLX indexing.cpp / gather_front.h).
      - 18:35 research agent (MLX gemm_nax.h has_output, llama.cpp mul_mm_tensor, NVIDIA tile quantization, stream-K):
        our shifted edge tile let simdgroups with no own rows run the full K loop -> now barriers only (naxm + split-K
        spec). Rides g46's deploy; g47 = phone tests + tune shift-on-every-edge vs half on the thin-edge losers. Next
        idea if thin edges still lose: fold the thin edge into the previous row tile (BM 64 + r, one fewer weight pass).
      - 18:19 PACE: L1 iPhone 756 / 775 won, 19 lost, 0 unmeasured | min 0.90 / avg 1.33 / geomean 1.28 / max 3.57;
        +4 / 25 min (target 25). Bottleneck: r30 raced kernels the next deploy changes (would race the 97 cells twice) ->
        r30 cancelled before writing rows; q48 = ONE deploy (idle simdgroups + embedding_vec) + tests + 3 tunes back to
        back (thin edges shift-all vs half, LM o < 400 epilogue, qemb vec) + the 97-cell race once.
      - 18:28 g47 WIN: with idle simdgroups skipping the K loop, the shifted edge wins on THIN edges too: LM qkv 146 /
        149 / 151 / 200 x0.89 / 0.89 / 0.90 / 0.95 (all 4 were losers), LM down 394 / 478 x0.98. Rules -> generate:
        fastm_shift 1 + fastm_rows 100-100000 + sk_shift 1. r30 radius widened to every LM cell whose kernel changes
        (qkv 100+, o 400+, down, with an edge tile or newly specialized): 174 cells, ~45 min, after g45 / g46.
      - 18:31 g45 WIN: shifted epilogue GEMM on LM o < 400: 354 / 382 x0.93 / 0.90 (both losers), 356-361 x0.92, 244
        x0.94 -> generate:f16.tensor_fastm_epi 100-100000; r30 radius + LM o 100-399 = 230 cells (~60 min, one race for
        all four rules; checked every 5 min).
      - 18:35 g46 qemb: embedding_vec arms within noise (baseline arms themselves swing x0.91-1.00; 2 / 4 / 16 halves,
        256-1024 groups: no consistent win on 508 / 515 / 2048 / 44) -> dead, default stays 8 x (128 x 2), no rule.
      - 18:48 L1 iPhone 767 / 775 won, 8 lost, 0 unmeasured | min 0.74 / avg 1.33 / geomean 1.28 / max 3.57 (r31 = the 19
        losers only, ~5 min, with the 4 new LM rules: +11). 230-cell radius race dropped (user: losers first; guard race
        only of at-risk cells, only after flips). Left: qkv 151 / 200 (spikes, guard re-racing) / 1167, down 90, o 354 /
        382, qemb 508, enc proj2 1455. User: pause after this measurement.
      - 18:53 PAUSED (user). L1 iPhone 769 / 775 won, 6 lost, 0 unmeasured | min 0.92 / avg 1.33 / geomean 1.29 / max
        3.57. Losers: qkv 1167 1.088, down 90 1.066, qemb 508 1.047, o 382 1.040, qkv 200 1.017, enc proj2 1455 1.015.
        Not done yet: guard race of at-risk (>= 0.98) cells under the 4 new LM rules. Next (user idea 18:50): every
        kernel change = a new variant, dispatch picks per shape from tune data (old kernel where the new one is not
        clearly faster) -> no change can regress a shape.
      - 18:58 RESUMED (user "keep going"). r32 = guard race of the 37 at-risk winners (>= 0.98) under the 4 new LM rules
        (~10 min); g48 (~3 min) = LM losers: qkv 1167 on the shifted GEMM instead of rms+GEMM, 64x64 tile on o 382 / qkv
        200, thin off at down 90; g49 (~2 min) = encoder edge shift on enc proj2 1455. Rules from these only for the
        shapes that win (specialize, never regress).
      - 19:02 PAUSED: user took the iPhone. r32 guard race stopped before writing rows; g48 / g49 not started (scripts in
        the scratchpad, rerun as is). Count unchanged: 769 / 775 won, 6 lost.
      - 21:15 RESUMED 20:58. g48: only qkv 200 64x64 x0.977 (rest noise / none); g49: encoder shift wins (proj2 1455 x0.974,
        qkv 1455 x0.987, proj2 383 x0.910) -> encoder:f16.tensor_fastm_shift 1. Guard race r32 (37 at-risk winners): the
        new LM shift rules made qkv 414 / 424 / 452 / 508 x1.03-1.07 and down 385 / 412 / 414 / 444 x1.08-1.10 slower
        (ours new / old) -> SPECIALIZE: new f16.tensor_fastm_shift_rows / f16.tensor_sk_shift_rows / f16.tensor_fastm_tile_rows
        (per-shape row lists), those rows back to the old code, their r32 rows void. Count 762 / 775, 13 lost.
        q50 = deploy + tests + r33 (13 losers + 5 at-risk encoder cells, ~5 min).
      - 21:25 r33: L1 iPhone 766 / 775 won, 9 lost | min 0.88 / avg 1.33 / geomean 1.29 / max 3.57 (enc proj2 1455 flipped;
        tests 1216 passed). Losers: o 277 1.14, down 90 1.08 / 88 1.06, qkv 1872 1.08 / 1167 1.08 / 200 1.02, qemb 508 1.06,
        down 1167 1.01, enc proj2 3902 1.006. qkv 1167 / 1872 (thin edges 15 / 16 rows) run the rms+GEMM kernel, which had
        no edge shift -> its spec twin now shifts + idles (MLX has_output), only on f16.rms_gemm_shift rows. q51 = deploy +
        tests + tunes g50 (qkv 1167 / 1872 / 1459 / 2048) + g51 (o 277: shift off vs old epilogue range), ~7 min.
      - 21:28 g50 WIN: rms+GEMM spec + shifted edge: qkv 1167 / 1459 / 1872 / 2048 x0.943 / 0.957 / 0.957 / 0.973 ->
        generate:f16.rms_gemm_shift 1024-2100. g51: o 277 already on its best option (shift off x1.04, old range x1.08).
        r34 = 9 losers + qkv 1459 / 1473 / 2048 (~4 min); g52 = down 88 / 90 thin off -> split-K (5 rounds).
      - 21:33 r34: L1 iPhone 765 / 775 won, 10 lost | min 0.94 / avg 1.33 / geomean 1.29 / max 3.57. o 277 flipped (0.87);
        qkv 1459 / 1473 / 2048 now 1.03-1.04 (our times down, MLX's faster this run) -> need more speed there: g53 = rms+GEMM
        tile tune on qkv 1024+ after g52.
      - 21:36 g52 down 88 / 90 thin off: no signal (baseline arms differ 7 %) -> no rule. g53: rms+GEMM 64x128 tile x0.983-0.985
        on qkv 1167 / 1459 / 2048 (1473 even, 128x128 x1.02) -> generate:f16.rms_gemm_epi_tile 64x128; r35 = the 10 losers.
      - 21:50 r35: L1 iPhone 765 / 775 won, 10 lost | min 0.94 / avg 1.33 / geomean 1.29 / max 3.57; losers 1-7 % (down 88 / 90,
        qkv 1459 / 1473 / 2048 / 1872 / 1167 / 200, qemb 508, down 1167): rules exhausted -> kernel work. qkv 1024+: the rstd
        pass over x (~2 % of the call) folded into the GEMM K loop (new _q twins: per-row sum of squares from the loaded A
        fragments, lanes xor 1 / 8, FlashNorm arXiv 2407.09577), only on f16.rms_gemm_shift rows with f16.rms_gemm_ssq 1.
        q52 = deploy + tests + g54 tune (~6 min).
      - 21:55 g54 DEAD: in-K-loop rstd x1.05-1.09 SLOWER on qkv 1167-2048 (the per-step float squares in the inner loop cost
        more than the rstd pass saves; tests passed) -> variant deleted (no flag kept).
      - 22:05 g55 split-K count on down 1167 / 1459: no effect. Split timing (qlmg / qlmr): our GEMM alone at 1459 = 2.44 ms /
        call, MLX rmsnorm + GEMM ~2.52, our fused rms+GEMM 2.55 -> the loss is the fusion's ~0.11 ms (rstd pass + its
        barrier + in-loop gamma), not the GEMM. Unfused path inside the op x1.07-1.12 (g56). Retry of the in-loop rstd with
        only the lead simdgroup of each row band summing (1 / WN of the extra math, shared via threadgroup memory):
        q53 = deploy + tests + g57 tune (~6 min).
      - 22:12 g57 DEAD too: lead-simdgroup rstd x1.015-1.019 on qkv 1167 / 1872, 1459 / 1473 within noise -> deleted. The
        in-loop float math costs about what the rstd pass does; the qkv 1024+ gap (1-3 %) needs another idea.
      - 22:40 per-dispatch profile: on LM 1024+ rows the unfused rms path and plain GEMMs ran MPS
        (f16.mps_gemm_min_rows 1024), not our GEMM. g58 tune MPS off: down 1167 / 1459 x0.910 / 0.939, o 1167 / 1459 /
        2048 x0.931 / 0.989 / 0.988, qkv 1459 x0.951 with MPS off + unfused (rms_gemm_epi 0). Rules: generate:
        mps_gemm_min_rows 100000, generate: rms_gemm_epi 0. r36 = 10 losers + all LM 1024+ cells (24, ~7 min).
      - 23:05 L1 iPhone CLOSED by the user at 765 / 775 won, 10 lost, min 0.94 / avg 1.33 / geomean 1.29 / max 3.57
        ("good enough"). r36 stopped before any row; the two unraced g58 rules (LM MPS off, rms_gemm_epi 0) reverted so the
        shipped options match the recorded scorecard. Kept as a lead for later: LM 1024+ MPS off (g58). Next: Level 2
        forward pass on the iPhone.
      - 04:30 HARNESS: KernelBench's qlmattn N calls read the same inputs (no chain) and MLX's concurrent encoder
        (barriers only on buffer hazards; mlx issue #3263) overlapped them -- the model runs layer after layer. Same
        flaw qwattn had (-> qwattnc). Added qlmattnc on both sides (call i + 1's q = call i's output concat k | v, the
        same copy both sides; cache cap = pos + T rounded to 256 like mlx-lm, keys sliced to pos + T); iphone_cells maps
        every lmattn cell (prefill 4 + decode 32 calls) to qlmattnc; MLX app rebuilt 04:29. race4 races qlmattnc.
      - 04:30 export gap: MPS needs no [N, K] copy -- nn_patch.py runs the epilogue path on [K, N] weights (MPS takes B
        as stored); nn.sh: deploy 8 + phone test + ABBA kn vs nk at 3902; if equal, model.enc_weights back to kn (no
        export / package change).
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) iPhone small-M GEMM losers (sweep chunk 0: o(enc) 32 1.67, proj1(enc) 32 1.18, down 90 1.06): thin-path A/B
      queued after the sweep (iph_ab_thin.sh: thin off / ks 1, 4 / bk 128 / rb 2 / small tile <= 128, balanced)
      - Search online first: done 02:53 (MLX dense split-K only at M*N >= 2048^2, K >= 10240 (mlx #3584 quote): at
        M = 32 MLX runs a plain steel tile; our thin path = one 32x32x64 matmul2d per K chunk, K split 2)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) iPhone short prefill attention losers (qlmattn 50 1.11, 90 1.16): attn_tensor_sg A/B (8 = 128 query rows / TG
      -> 16 TGs at T 50; 4 / 2 / 1) queued after the thin A/B (iph_ab_attn.sh)
      - Search online first: done 03:30 (an Apple fa_prefill kernel: simdgroups per TG set occupancy; FA3 low-occupancy
      - 06:35 MLX SDPA dispatch read (mlx/backend/metal/scaled_dot_product_attention.cpp): NAX full attention for
        D 128 = bq 64, bk 32, wm 4 (4 simdgroups x 16 rows), grid (ceil(qL / 64), H, B); ours on the iPhone = sg 8 (128
        query rows / TG) -> the A/B's sg 4 arm IS MLX's tile. Queries <= 8 rows: vector / split-KV paths (NAX split:
        bq 16, target 320 TGs)
        paper: few work tiles -> split more; Metal FA tutorial Br = Bc = 32)
    - [x] 2026-12-10 02:45 certhead (Mac 1.06, iPhone 1.42) -> token-out prefill graph: a greedy request without logprobs
      runs its final prefill chunk through the certified fused head (the decode op: Mac 0.895, iPhone 0.54) and reads
      token 0 (8 bytes) instead of the logits row + host argmax; certhead / rms 1 leave the E2E graph
      - Search online first: done 02:42 (llama.cpp backend greedy sampler PR 17004: only the token leaves the device;
        mlx-native argmax: 8-byte readback instead of the logits row)
      - staged patch3/prefill_tok.py (model tok_out, export prefill_tok graph + alias, lk::text prefillTok; env
        LOKINFER_NO_PREFILL_TOK=1 = the logits path); dry-run applies cleanly; post.sh: after rows.sh -> apply + tests
        -> (head options set) re-export -> pipeline tests both paths -> re-trace
- [x] S11 L2 forward pass at every shape
  - Search online first: references' forward passes per engine (engines.md), our phase-2 notes
  - [x] Mac L2 scorecard N / N -- 42 / 42 sampled shapes won (1.005 / 1.27 / 2.56x), cb-idle item closed 2026-12-10
    - 09:43 METHOD CHANGE (user: running too much is crazy): sampled shapes (min / max / even points / kernel-switch and
      alignment edges), fastest reference only (mlx-audio for prefill / decode), one pass + marginal repeats, cool only
      before heating blocks (docs/benchmarking.md 'Benchmark fast without losing the answer'). Live cells 77 -> 8; long
      clips ours vs mlx-audio only. Remaining S11 Mac ~35 min. Also for the iPhone L1 resume (775 -> ~120 cells)
    - 09:57 25 / 42 run, 25 won (min 1.05 / avg 1.25 / max 1.72x); prefill lead shrinks with length (s300 1.05x) ->
      s1200 prefill at risk; if it loses: profile the chunked prefill (prof-lokinfer run) first
    - 10:03 user: "people that run benchmarks on GPU never wait 10 minutes doing nothing", "do benchmark the right way":
      idle cool-downs removed (--no-cool: engines alternated back to back, warm rows flagged); final run started
      (s1200 3 cells per cell + ctx / live 14 cells one block per engine); online research on real Mac benchmark
      practice (llama-bench, MLX benchmarks, Apple Metal guidance) running -> method doc update
      - 10:08 done: docs/benchmarking.md 'How Mac GPU benchmarks are done for real' (warm-up, alternate engines in
        randomized order, >= 5 reps, <= 2-5 s pauses, median / mean +- std, thermal recorded not waited on)
    - 10:24 s1200 prefill 1.42x (conservative); s1200 decode cells VOIDED (inconsistent readings) -> controlled re-measure;
      ctx + live 14 cells running (one block per engine, alternated)
    - 10:37 ROOT CAUSE of the slowdowns = Mac in use (Chrome 112 % CPU + audio): ctx / live run voided; busy-machine check
      per block added; the 14 ctx / live cells + s1200 decode (C 15616 / 16384 / 17500 / 19583) wait for a quiet Mac
    - 10:42 faster tool: bench/l2/qwen_l2_ab.py (one process, both engines, alternated calls); ctx / live 1 pair kept;
      s1200 decode via the in-process tool (pilot); S11 Mac 26 / 42 won so far (1.05 / 1.30 / 2.56x)
    - 10:49 in-process tool failed its pilot for decode (both runtimes in one process: decode 5-6x slow on both) ->
      separate processes, short per-clip blocks alternated, no cool waits: last 16 cells running (~11 min)
    - 10:52 10:30-10:52 rows VOIDED: heavy KERNEL thermal pressure (notifyutil level 2) while thermalState said 1 and
      die 47 C -> both engines 6-10x slow (decode 50-140 vs 9-10 ms); the 10:49 in-process verdict was this too.
      mac_soc_temp.pressure_level() + qwen_fwd.py pressure gate (wait < heavy, void heavy blocks); last 16 cells
      relaunched 10:52 (~12 min)
    - 10:54 moderate pressure throttles too -> blocks start at nominal only; relaunched 10:54 with mlx-qwen3-asr added
      on ctx / live (fastest-reference rule; the 'mlx-audio s2 slow path' was a throttled row, clean 33 ms); command-buffer idle research running
    - 10:57 user: run, record, finish. Gates opt-in; final run of the 16 cells started 10:57 (~12 min), no interruptions
    - 11:07 S11 Mac 40 / 42 run, 29 won. The 14 ctx / live cells were measured with the GPU throttled (decode 50-70 ms on all 3 engines vs 10 ms clean; thermal pressure moderate / heavy for 40 min at die 46 C): their ratios scatter 0.38-2.5x, 11 'losses' unconfirmed -> one re-run of those 14 when pressure reads nominal; s1200 decode 2 cells running
    - 11:15 S11 Mac 42 / 42 RUN, 31 won (s1200 decode @15616 1.02x, @19583 1.005x). 11 losses all among the 14 ctx / live cells measured on the throttled GPU: one re-run of those 14 running now (best per side kept)
    - 11:25 S11 re-run of the 14 ctx / live cells also throttled (3-10x slow, ratios flip between runs: noise > signal), BUT two losers repeat in both runs: tail prefill at offset 9 (s10~160 / 209 / 272: ours 1.4-2.5x slower) and ctx decode (s10~225@226 / @246: 1.1-1.4x) -> real slow path when prefill starts at a non-zero position; next: research + prof-lokinfer tail vs full prefill
    - 11:27 S11: tail-prefill 'slow path' DISPROVEN (ours full s10~160 510-666 ms vs tail @9 517-635 ms, back to back). The machine is the problem: prof-lokinfer power on prefill:s10 = GPU 682 MHz at 98 % active, 11.8 W (M2 Max full clock ~1.4 GHz); prefill 3-10x slower than this morning (55 ms); load average 10-13 with ~idle CPU (I/O waits), 15 GB of 16 GB swap used on 32 GB RAM, Spotlight indexing 110 % CPU, uptime 11 days. Recommendation: reboot before the 14 ctx / live cells are re-measured (~8 min after)
    - [x] S11 Mac: re-measure the 14 ctx / live cells (tail-prefill slow path disproven 11:27)
      - 11:43 S11 Mac 42 / 42 WON (min 1.005 / avg 1.27 / max 2.56x). The 14 ctx / live cells on the healthy GPU: all won 1.08-1.37x (tail prefill 1.08-1.35x, ctx prefill 1.09-1.15x, ctx decode 1.37x: 13.1 vs 17.9 ms). Weakest: s1200 decode 1.02x / 1.005x (measured on the throttled GPU, 11:08-11:14). Note: this 4-min run itself drove kernel pressure 0 -> 4 (die 42 -> 62 C): the Mac heats fast under back-to-back GPU work
      - 11:38 S11: GPU recovered by itself (prof-lokinfer power: 1314 MHz at 100 %, prefill:s10 62 ms vs 55 clean); the 14 ctx / live cells running once now into a separate file (l2_healthy.jsonl), ~8 min
      - Research (11:30, for any ctx / live cell still losing after the reboot): MLX 0.32.5 runs these as steel
        attention (BQ 32, BK 16, WM 4, grid ceil(qL/32) x 16 heads, mask="causal" -> qL_off = kL - qL, loop bound
        kb_lim = ceil(q_max / BK), per-element mask only on diagonal blocks); llama.cpp: vec kernel below 20 queries,
        else 8 q x 64 k tiles + a materialized mask classified per block (skip / mixed / unmasked). Check ours: loop
        bound at the tile's last visible key, diagonal-only masking, threadgroups >= MLX's at qL 150-340
      - Search online first: MLX sdpa with a KV cache offset (mlx/backend/metal/scaled_dot_product_attention.cpp, steel attention causal + offset), llama.cpp flash-attn with n_kv > n_q
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) S11 Mac loser: ctx decode after a padded prefix (s10~225@226 / @246) 1.1-1.4x
      - Search online first: done 09:57 (prefill compute-bound + linear in context: arXiv 2511.05502 / 2610.31479; chunking
        is a memory bound in BaseRT (arXiv 2607.00501); no public numbers for chunked prefill over a cached prefix -> own
        per-op profile is the evidence)
    - [x] (superseded: S10 / S11 closed by the user 2026-12-12) 2026-12-10 06:36 started (user: "since iphone is idle start S11"): bench/l2/qwen_fwd.py = 28 cells (s2..s1200:
      enc, prefill (token-out graph), decode at C = T + 1 and the last C) vs MLX (mlx-audio runner), balanced rounds
      ours / MLX / MLX / ours; bench_qwen3asr.py got the E2E graphs (token_io decode, prefill_tok) + kind:clip@C cells.
      First s10 rows: enc 21.0 vs 28.9 ms (0.72), prefill 55.8 vs 75.5 (0.74), decode 10.2 ms. Still to add: ctx /
      dictation / live shapes (custom prompts: the MLX runner takes clips only)
      - Search online first: done 06:37 (no public per-stage MLX Qwen3-ASR numbers; mlx-qwen3-asr (moona3k) ships
        docs/BENCHMARKS.md + claims 4.2x PyTorch; soniqo / OminiX-MLX are E2E RTF only). Check whether mlx-qwen3-asr's
        forward pass beats mlx-audio's (the reference must be the fastest MLX port)
      - 06:40 second MLX reference wired: bench/models/runners/qwen3asr_mlxq.py (mlx-qwen3-asr's own audio_tower /
        prefill / step + argmax, MRoPE positions, teacher-forced cache) + qwen_fwd.py --sides ours,mlxq,mlxq,ours; a
        cell's reference = the faster MLX port; queued after the mlx-audio pass
      - 06:58 round 1 (mlx-audio) INVALID: the MLX process swapped (swap 10.2 -> 16.2 GB; s10 enc 94.6 vs 28.9 ms
        standalone) -> rows dropped; swap sampled per round from now on; 7 last-context decode cells lost to the harness's
        'decode:<clip>' renaming -> parser fixed, fill pass queued (l2_fill.sh)
      - 07:09 round 2 (no swap) MLX still 3-10x slower than standalone (enc s10 275.6 vs 28.9 ms): MLX numbers not
        trusted; check a fresh-process rerun of the small cells, else one MLX process per clip
      - 07:21 cause = a machine-wide slowdown ~06:43-07:20 (ours 4-7x slower too; fresh MLX process as slow; cleared
        by 07:20, unknown origin) -> rounds 1-3 dropped; canary added (enc:s10 > 1.15x best = round dropped); rerun
        mlx, mlxq, ours, mlxq, mlx running
      - 07:59 MLX L2 numbers 2.5-5x above the recorded S7 E2E (mlx-audio clip-10s TPOT 10.3 ms vs L2 decode 25-60;
        TTFT 155 vs L2 enc + prefill ~370) -> wrong; rule: every L2 reference number cross-checked against its E2E
      - 08:07 ROOT CAUSE thermal: thermalpressurelevel 2 (heavy) while pmset said nominal; GPU 444 MHz / 2.4 W. Missed
        the documented mac_wait_cool protocol. qwen_fwd.py now = clip x engine blocks, mac_wait_cool before each, rotated,
        invalid if thermal > 0 at block end; cooled pass running (~1 h)
        - Search online first: done 08:08 (eclecticlight: powermetrics GPU MHz / residency per run to prove throttling;
          rtings: loop-and-compare protocol; community: up to 30 % run-to-run GPU variance from DVFS / thermal; no doc maps
          thermalState levels to clocks -> our own reading: level 2 = GPU ~444 MHz)
      - 08:15 slowdowns also hit at thermal 0 (intermittent, machine-wide); scoring = per-side min over >= 2 cooled
        blocks; 2 passes running (~1 h)
      - 08:49 long clips: s1200 block hit thermal 3; s300 / s1200 rerun one cell per block, warm (<= 2) rows accepted and
        flagged (every engine from the same cool start); interim 20 / 20 won on s2..s111
      - 09:08 ctx-short / ctx-long cells added ('s10~T': s10's prompt + system context to 225 / 1167 ids = the scenario
        shapes; decode C from the trace ranges); mlx-audio now runs its runner directly on our inputs (custom prompts);
        queued after the long clips. Still to cover: tts-dictation / dictation-growing / live tail prefills
      - 09:10 live / dictation shapes mined from the recorded E2E raw (perf/e2e-raw/2026-12-09T01-54-20_*mac-gpu.jsonl:
        per-update cached_tokens 0 / 9 / 113) + the trace's tail rows (live-10s 44..151, live-30s 44..131, live-2min
        44..151, dictation-growing 44..226): cells = tail prefill of T rows at pos P (P = 9 or 113). Needs a
        'prefill-at-P' case in all 3 runners (cache filled to P untimed, the tail timed, trimmed after) -> next
        - 09:14 done: prefill-at-P in the 3 runners, 77 live / dictation tail cells; smoke + 2 passes queued after ctx
        - 09:38 ctx / live runs: ours vs mlx-audio only (mlx-audio = the faster MLX port on all 16 prefill / decode cells)
    - 2026-12-10 03:05 cb-idle lead (our command buffers on big rows hold GPU idle their kernels do not; grows with the
      process's live allocations): lokinfer already keeps ONE residency set on the queue (gpu.cpp), allocations added
      per buffer. Hypothesis: commit-time residency work grows with the set's allocation count. First experiment:
      one small kernel's cb time with 10 / 1k / 10k dummy allocations in the set
      (2026-12-10 04:05 data point: LM qkv 174..251 under CHAIN 16: cb span ~3.7x kernel time, 4.6 vs 1.26 ms); if it tracks the count -> weights
      suballocated from a few arenas / heaps.
      - 06:34 RESULT: rejected. bench/kernels/cb_residency.py (prof overhead measure(), rmsnorm 1 / 1455 rows, 0 -> 100 ->
        1000 -> 4000 -> back to 0 extra 64 KB allocations): GPU start 83-95 / 101-103 us, busy 27.3 / 97.3 us, flat;
        0 residency commits per call. The race-harness cb idle (span ~3.7x kernel at CHAIN 16) is not residency-set
        size -> next: gaps inside a command buffer between dependent dispatches, measured on the forward pass itself
        (prof-lokinfer overhead / run on the L2 cases)
      - 03:14 tool written: bench/kernels/cb_residency.py (prof overhead measure() while holding 0..4000 extra
        allocations, up and back down); runs when the Mac GPU is free
      - Search online first: done 03:05 (Apple "Simplifying GPU resource management with residency sets": residency
        work at commit can delay the GPU start; per-resource overhead scales with count; UE forum: one set for every
        allocation fixed residency stalls; mlx-native: arena buffer pool + one residency set). No direct benchmark.
    - 2026-12-10 02:31 shapes (from perf/qwen3-asr-shapes.json): encoder n chunks {2..18, 30, 112, 301, 1200}; prefill
      T per scenario (offline 44..1473 at pos 0; clip-5min / clip-20min = 2048-row chunks + a tail at pos 2048; live =
      tail prefills at pos > 0: pos not in the trace -> add it to asr_shapes rows first); decode C = each scenario's
      [first, last] range. Tools: bench/models/bench_qwen3asr.py (+ _baselines.py MLX) cases enc / prefill / decode.
  - [x] iPhone L2 scorecard 38 / 38 won (min 1.004 / avg 1.19 / geomean 1.16 / max 2.11 vs the best ref per shape) -- accepted by the user 2026-12-12 ('it's fine, move on to l3')
    - 2026-12-12 11:20 started. Step 1 (user-approved): 38 cells = the Mac L2 list without clip-20min (iPhone KV cap
      5 min): enc / prefill / decode first + last C for s2..s300, ctx-short / ctx-long, 8 live tails at pos 9. Step 2:
      bench/l2/qwen_iphone_fwd.py, each cell vs its fastest recorded iPhone GPU references (user: "best ref per shape"):
      enc + short prefill MLX Swift; prefill >= 1000 rows MLX Swift + Core ML + Core AI; decode llama.cpp Metal + MLX
      Swift; per block one launch per side, order rotated, 30 s settle each, thermal recorded. Tools extended: MLX
      Swift Bench.swift ('clip~T' padding, 'prefill@P' tails), Core AI / ML harness ('prefill:T'), our iPhone bench
      ('~T', 'prefill@P', 'decode@C', LokiHost auto-start). 6 runs of 10-15 min (s2+s5, s10+s30, s111, s300, ctx, live).
      Step 3 (optimize) only after the table.
      - Search online first: done 11:05 (arXiv 2603.23640: iPhone MLX Swift halves throughput within 2 iterations from
        DVFS -> alternate engines, short blocks, record thermal per row)
      - 11:24 run 1 (s2 + s5): 8 / 8 won (enc 0.61-0.69, prefill 0.82-0.97, decode 0.98-0.996 vs llama.cpp Metal).
        11:30 s10 + s30: 8 / 8 won (enc 0.47-0.49, prefill 0.88-0.91, decode 0.96-0.97).
      - 11:34 iPhone DISK FULL: Core AI specializes the 3.2 GB .aimodel on the phone (MPSGraph executable package,
        ~9 GB scratch) -> 'volume User is out of space', then LokiHost's reinstall failed too. devicectl has no delete:
        overwrite a file with an empty one (devicectl device copy to --source empty). Freed ~24 GB (user OK): superseded
        Core ML cmlfull + archived Llama 3.2 3B quant baselines (GGUF + MLX). Run 3 = s111 + s300 with all 5 sides.
      - 11:54 run 3 done: s111 + s300 8 / 8 won (prefill s300 1325 ms vs MLX Swift 1446 / Core AI 1543 / Core ML 1689).
        L2 iPhone 24 / 38 measured, 24 won, min 1.004 (decode s2@51 vs llama.cpp Metal). Run 4 = ctx + live (14 cells).
      - 12:05 STEP 2 DONE: L2 iPhone 38 / 38 won | speedup vs best ref min 1.004 / avg 1.19 / geomean 1.16 / max 2.11
        (rows: perf/l2/qwen3asr-iphone-l2.jsonl). enc 1.44-2.11x, prefill 1.02-1.21x, live tails 1.02-1.15x, decode
        1.00-1.04x (thinnest: decode s2@51 1.004x / @58 1.01x vs llama.cpp Metal, prefill s2 1.03x, tail 53@9 1.02x).
        MLX Swift beat Core ML / Core AI on every long prefill this time. Step 3 skipped (user: 'it's fine').
- [x] S12 L3 E2E record + beat ourselves (ladder)
  - Search online first: details doc 'Beating yourself', per lever: pipelining / overlap / window batching sources
  - done only when perf/e2e.html shows it (quote the #1 counts)
  - note (2026-12-09): the S10 encoder changes (layernorm_gemm ops in the graph, mid-tile rule, one-pass LayerNorm) reach the C++ pipeline only after the Qwen3-ASR model packages are re-exported (scripts/build-lokinfer-models.py) and the app's metallib refreshed
  - [x] Mac E2E: #1 every card, clear margin -- perf/e2e.html Mac: 12 / 12 #1 (TTFT 1.06-1.56x, TPOT 1.06-1.25x; commit 6d393d8; user 2026-12-10: 'ok, so good')
    - 12:31 S12 Mac started (user: 'then move to s12'). Recorded page today (perf/e2e-results.json, 12-09): lokinfer #1 on 22 / 24 Mac cards; losers clip-30s TTFT 0.91x (vs mlx-qwen3-asr), tts-dictation TTFT 0.97x; thin: clip-2min TTFT 1.01x, clip-5min / clip-2min TPOT 1.05-1.06x. First pilot (11:49) killed with exit 137 before output; relaunched 12:31 in the background (clip-30s, tts-dictation, clip-2min vs mlx-qwen3-asr, --quick)
    - 12:35 S12 Mac pilot (12:31, 1 round): clip-30s TTFT 191 vs mlx-qwen3-asr 238 (1.24x), TPOT 9.25 vs 12.8; clip-2min TTFT 710 vs 816 (1.15x); tts-dictation TTFT 155.0 vs 154.6 (tie, rep spread 141-169 ms; our prefill min there 88.5 vs MLX 104 over 12-09 runs = 1.17x). The two recorded 'losers' come from one noisy pre-S10 lokinfer session (12-08 22:34, round medians 294 / 249). Health check OK (1398 MHz, prefill:s10 55.6 ms); iPhone WIP kernels stashed (stash@{0}) so the record builds afa3de7 clean; lokinfer record of all 13 cards started (2 rounds x 2 repeats, ~15 min)
    - 12:46 S12 record stopped before writing (page untouched): the scenario order runs clip-20min (112 s) right before ctx / auto-lang / tts / dictation, and every card after it ran ~2x slow (TPOT 17-24 ms vs 9; ctx-short TTFT 375 vs 140). Relaunched as 2 sessions: the 12 short cards, then clip-20min alone (last). Lesson: a long heat-soak card goes last / alone in an E2E record
    - 12:50 S12 record attempt 2 stopped before writing (page untouched): slow from the FIRST card (clip-2s TTFT 85.8 vs 41.8 ms an hour earlier, TPOT 11.8 vs 8.1) because the harness cool-down (scripts/mac_wait_cool.py) checked only thermalState (0) while the kernel pressure level was 1-2. Fixed: the cool-down also waits for pressure level 0 (the protocol's intent: blocks start nominal). Relaunched 12:50 (12 short cards, then clip-20min alone)
    - 12:55 S12 record attempt 3 stopped before writing (page untouched): started nominal but this Mac throttles within ~1 min of continuous GPU work today (clip-2s 59 vs 42 ms, clip-5min TPOT 20 vs 12 by card 6). Now one card per session with mac_wait_cool (pressure 0) before each, clip-20min last (llama-bench --delay practice); ~30 min
    - 13:04 PAUSED by the user. S12 Mac record stopped after card 1 of 12: clip-2s recorded (TTFT 39.7 ms, TPOT 8.27 ms; page updated 13:02); the other 11 cards keep their 12-09 rows. Resume: the per-card loop (mac_wait_cool before each card, clip-20min last), starting at clip-5s. iPhone WIP kernels restored from the stash (uncommitted)
    - 13:42 S12 RESUMED (user: keep going): per-card cooled record from clip-5s (11 cards, clip-20min last, ~30 min); iPhone WIP re-stashed for a clean build; pressure 0 at start
    - 13:52 S12 (user: 'you've been on 1 card for 10 minutes'): each ~20 s card waited 3 x 92 s (my pre-card cool-down + the harness's per-round one, each with a 90 s floor) at die 35 C, pressure 0 = pure idle. Fixed: scripts/mac_wait_cool.py floor from LOKINFER_COOL_MIN_S (10 s for this record; the pressure-0 gate stays), my extra cool-down dropped. Recorded so far: clip-2s 39.7 / 8.27, clip-5s 54.0 / 8.93, clip-10s 83.3 / 8.84 ms (all ahead)
    - 13:55 PAUSED by the user. S12 Mac: 7 / 12 cards recorded today, all ahead of the best reference (clip-2s, clip-5s, clip-10s, clip-30s, auto-lang, tts-dictation, dictation-growing; both old losers flipped: clip-30s TTFT 1.32x, tts-dictation 1.39x). Left: ctx-short, ctx-long, clip-2min, clip-5min, clip-20min (run with LOKINFER_COOL_MIN_S=10, clip-20min last). iPhone WIP restored from the stash
    - 14:11 S12 RESUMED (user: keep going): last 5 cards ctx-short, ctx-long, clip-2min, clip-5min, clip-20min (10 s cool floor + pressure-0 gate, clip-20min last; ~10 min); iPhone WIP re-stashed; pressure 0
    - 14:14 ctx-short 116.3 vs 165.5 ms (1.42x), ctx-long 417.0 vs 529.5 (1.27x), clip-2min 792.6 vs 840.2 (1.06x, thin: pilot was 710 -> profile after the record)
    - 14:22 clip-5min recorded LOSER 3171 vs 2809.9 ms (mlx-audio-swift): round 1 2086 ms (1.35x win), round 2 4256 ms / TPOT 21 (throttled mid-round although the cool-down ended at pressure 0); outlier round -> re-run clip-5min after clip-20min, then check GPU clocks if round 2 repeats
    - 14:24 clip-2min gap explained: same build (afa3de7) in all sessions; pilot 678/743 ms (encoder 174-208, prefill 499-530, TPOT 9.9-10.5) vs record 779-810 (encoder 216-229, prefill 553-575, TPOT 10.8-11.1) = every stage ~8-10 % slower incl. decode -> GPU clock state, not code; no fix item
    - 14:43 clip-20min round 1 still running at 17 min (pressure 4 from 70 s in, then 2-3; ~3x slow). Harness note: per round on a >300 s card = id check + prime + 2 FULL warm runs (`while n_warm < 3`) + 1 timed run -> 4 full 20-min decodes per round; fix after the record: warm long cards with a short output
    - 14:49 clip-20min round 1 at 22 min (normal ~4.5): GPU 'Device Utilization' 34 % at pressure 1 -> GPU duty-cycling again (unhealthy-machine state seen 11:3x: swap 14.4/15 GB, 11 d uptime). Record continues (run, record, finish); a reboot is the known fix
    - 14:51 STOPPED clip-20min before it wrote: round 1 TTFT 139.4 s / TPOT 122 ms (normal 12.3 s / 17.6) = 11x slow. Health check 14:52: prefill:s10 226 ms median (healthy 55), GPU 444 MHz at 24 % active -> machine unhealthy (11 d uptime, swap 14.4/15 GB). Page keeps the 12-08 clip-20min row (12274 ms, 1.16x). BLOCKED on a reboot (user); clip-5min re-run + clip-20min re-record after it
    - 14:53 bench/e2e/run.py: warm-up for cards > 60 s now decodes 64 tokens (full prefill kept) instead of 2 full decodes per round; iPhone WIP stash popped
    - 14:53 queued: GPU health probe every 5 min (prefill:s10 < 80 ms) -> auto re-record clip-5min + clip-20min (stash iPhone WIP around it)
    - 15:03 GPU recovered on its own (probes 137 -> 103 -> 55 ms, no reboot): clip-5min + clip-20min re-record running (clean build, iPhone WIP stashed)
    - 15:05 clip-5min re-recorded: TTFT 1962 +- 34 ms vs 2809.9 (mlx-audio-swift) = 1.43x, TPOT 11.95 vs 12.87 (mlx-audio) = 1.08x; rounds 1979 / 1945 (healthy GPU) -> loser flipped; clip-20min recording
    - 15:14 clip-20min re-record round 1: TTFT 16.2 s / TPOT 50.7 ms (12-08: 12.3 s / 17.6) -- pressure 4 + GPU 34 % busy within the round although the probe read 55 ms: the 20-min decode alone throttles this Mac today. Next: same-session interleaved re-record lokinfer + mlx-audio-swift (+ mlx-audio for TPOT) so both see the same thermal state
    - 15:32 clip-20min RECORDED LOSER: TTFT 24.9 s (rounds 16.2 / 33.7) vs 14.25 s mlx-audio-swift = 0.57x, TPOT 84.7 vs 18.67 ms -- both rounds throttled (pressure 4, GPU 34 % busy). Same code ran 12.3 s on 12-08. Next (queued): S11 cb-idle check, then same-session interleaved lokinfer + mlx-audio-swift re-record
    - 15:38 S11 cb-idle item CLOSED 15:38 (bench/kernels/cb_idle_fwd.py, real LM graphs, pressure 0 at start, GPU slow-clocked): big rows have NO hidden idle -- prefill:s111 (T=1473) span / kernel sum 1.00 (1 gap > 100 us, <= 1.0 ms), decode:s111 1.03-1.04; small s10 calls span / sum 1.42-1.61 with 3-26 gaps of 0.1-4.8 ms while the host queued the next kernel 0.2-0.9 us earlier = OS GPU duty-cycling (throttled clocks: prefill:s10 kernels 142 ms vs ~50 healthy), not the runtime. No-timestamp busy / kernel sum: 1.17 (s10 prefill), 1.13 (s10 decode). No runtime fix needed
    - 15:42 clip-20min: 20-min interleaved record stopped (user: too long); relaunched interleaved lokinfer + mlx-audio-swift with NO cool-down waits (LOKINFER_COOL_CAP_S=10: both engines alternate in the same heat, ~10 min). S11 stays closed (user)
    - 16:05 interleaved round 1 (same heat, pressure 2-4): lokinfer TTFT 21.3 s / TPOT 106 ms vs mlx-audio-swift 68.9 s / 114 ms (3.2x / 1.08x); round 2 (order reversed) running
    - 16:31 clip-20min interleaved RECORDED (same heat, pressure 2-4): lokinfer TTFT 39.3 s (rounds 21.3 / 57.3) vs mlx-audio-swift 67.3 s = 1.71x, TPOT 111.1 vs 113.3 = 1.02x. Page still LOSES on this card: mlx-audio 19.7 s / 18.67 ms, llamacpp 20.5 s, mlx-qwen3-asr 22.8 s are 12-08 cool-Mac rows -> mixed thermal states. Clean fix: reboot, then one cool session lokinfer + mlx-audio (+ mlx-audio-swift)
    - 16:38 tooling committed (52b3824). Queued: GPU probe every 5 min -> on recovery record clip-20min lokinfer + mlx-audio interleaved (no cool waits); reboot still the reliable fix
    - 16:38 probe 61 ms (healthy) -> clip-20min lokinfer + mlx-audio interleaved record started
    - 17:02 no reboot (user). Throttling is the OS state (die 46 C, pressure 2, 94 W charger), not heat. Plan: every engine that beats us on clip-20min re-measured in the SAME heat: after the mlx-audio session, one session lokinfer + llamacpp + mlx-qwen3-asr (3 rounds, no cool waits, ~1 h). Same-heat so far: vs mlx-audio-swift 1.71x TTFT / 1.02x TPOT; vs mlx-audio round 1 15.6 vs 106 s
    - 17:04 clip-20min page rows = the 12-08 cool-Mac session for every engine (lokinfer 12.27 s / 17.6 ms vs mlx-audio-swift 14.25 s, mlx-audio 18.67 ms: 1.16x / 1.06x); today's throttled clip-20min runs stay in perf/e2e-raw only (same-heat: 1.71x vs mlx-audio-swift). S12 Mac page: 12 / 12 #1
  - [x] iPhone E2E: #1 every card, clear margin -- perf/e2e-results.json iPhone 11 / 11 #1 (TTFT 1.56-2.88x, TPOT 1.15-1.20x), re-recorded 2026-12-12, accepted by the user
    - 2026-12-12 12:10 started (user: 'move on to l3'). Recorded page (perf/e2e-results.json, iPhone GPU, rows of
      12-08 / 12-09): lokinfer #1 on 11 / 11 cards for TTFT (1.11-2.18x; thinnest clip-5s 94 vs transcribecpp 105 ms,
      clip-2s 1.27x) and TPOT (1.15-1.22x). Those rows predate the 12-10 / 12-11 iPhone L1 kernel rules -> re-record
      with today's build (package re-export + LokiHost metallib) to confirm, user's call.
    - 12:18 user: re-record (45 min OK). Qwen package re-exported (iphone_baselines.py now re-exports Qwen too: the
      tuned iPhone options ride in the export; checked: fastm / sk / rms shift rules in decode / generate /
      prefill_tok skels), LokiHost rebuilt from the current tree (phone Catch2 96 / 97 passed, 1 skipped). Session:
      lokinfer + llamacpp + mlx-audio-swift + transcribecpp, 11 cards, 2 rounds x 2 repeats, --record.
    - 12:28 PAUSED (user took the iPhone) in round 1 (lokinfer + llamacpp done, mlx-audio-swift mid-block); nothing
      recorded (the page keeps the 12-08 / 09 rows). Raw partial: perf/e2e-raw/2026-12-12T12-16-16_*. Round-1 lokinfer
      TTFT already well below the page (clip-2s 43.5 vs 68 ms, clip-5s 49.5-53 vs 94, clip-10s 77-83 vs 86).
      Resume: the same command from the start (~45 min).
    - 20:24 RECORDED (session 2026-12-12T19-37-40, 47 min, 44 rows): perf/e2e-results.json iPhone GPU = lokinfer #1
      on 11 / 11 cards for TTFT (1.56-2.88x) and 11 / 11 for TPOT (1.15-1.20x). Our own TTFT vs the 12-08 / 09 rows:
      short cards faster (clip-2s 43 vs 68, clip-5s 51 vs 94, clip-30s 175 vs 192), but ctx-long 485 vs 407,
      clip-5min 2333 vs 2014, ctx-short 128 vs 112, tts-dictation 141 vs 126 (session ran warm: fair / serious,
      300 s cool-downs). Waiting for the user's verdict on L3.
  - [x] ladder rungs recorded; keep beating our own best -- marked done by the user 2026-12-10 ('good enough')
- [x] S13 Doc sweep + usual tests (user 2026-12-12: NO release, NO tag, NO full-test procedure) — DONE 2026-12-13
  - Search online first: implementation-instructions step 7
  - [x] usual correctness / unit tests (default tiers) pass on Mac + iPhone
    - 2026-12-12 21:30 normal suite (scripts/test.sh tiers, no --run-long; user): Mac unit 97 / 97, lit 30 / 30, pytest
      15145 passed / 9 failed (26 min). The 9 (transcribe CLI / config) all pass alone (30 / 30): GPU timeouts from the Mac
      and iPhone suites running the same heavy local tests at once. Fix: the 4 Mac-local files (test_transcribe_cli /
      _config, test_speech_stt, test_text_audio) marked local_only (the iPhone run only duplicated them). Mac pytest
      re-running for a clean record; iPhone pytest at ~2.2k / 18.6k (kernel tests ~165 / min, ~1 h 40 left)
    - 21:55 Mac pytest re-run: 15154 passed / 0 failed / 3431 skipped (22 min) -> Mac all green (unit 97, lit 30, pytest).
      iPhone pytest (started before the local_only fix): 12898 passed / 5 failed / 5682 skipped (49 min); 4 of the 5 =
      the Mac-local files (now 86 / 86 skipped with --device=iphone); the 5th = the accepted Kokoro
      test_free_running_durations_match[app47m] (36.7 dB vs 37.45, same value as 11-07 / 11-14). iPhone Catch2 96 / 97 + 1
      skipped (deploy 12-12).
    - 22:40 PAUSED by the user. Kokoro app47m fix (user: fix the SNR): the iPhone CPU harmonic source rounded SineGen's
      ~1e6 rad phase to f32 (torch's op order, ~0.06 rad); the phase table, rad, interpolation weights and sine reduction
      now run in double (kernels/cpu/kokoro_signal.cpp, neon_math.h sin4FromDouble). Mac audio SNR vs f64: app47m 37.8 ->
      51.8 dB, real_speed125 42.2 -> 48.5, app47f 39.4 -> 58.3 (torch f32 40.5 / 45.1 / 39.6). Kernel tests now judge vs the
      float64 SourceModuleHnNSF; Mac Kokoro model + kernel tests 223 / 223. Kernel time unchanged on the Mac (old / new
      0.213 / 0.212 ms at 274 frames). iPhone: deploy + Catch2 96 / 97 OK; the phone SNR run hung on a stuck LokiHost,
      host restarted without its watchdog -> redeploy was running when paused. Left: redeploy, iPhone
      test_free_running_durations_match, iPhone kernel time check, docs (correctness-testing.md known-failure paragraph,
      Kokoro diary), then the iPhone normal suite green.
    - 2026-12-13 06:45 RESUMED + iPhone confirmed: redeploy (Catch2 96 / 97, 1 skipped);
      test_free_running_durations_match 26 / 26 on the iPhone (app47m 51.7 dB, was 36.7; every case 37.6-75.0 dB vs
      torch f32 25.6-45.1); all Kokoro model + kernel tests on the iPhone 219 passed / 0 failed. Speed (no record, nominal,
      vs the 12-07 rows): GPU word / app47m / app59f 30.51 / 59.76 / 64.35 ms (30.26 / 60.23 / 64.82), CPU 40.98 / 85.48 /
      92.67 (42.48 / 101.8 / 110.4). Docs: correctness-testing.md (former known failure), Kokoro diary.
      Normal suite: Mac all green (re-run 15154 / 0 failed); iPhone: the 5 red of its 12-12 run are fixed (4 Mac-local
      files skip with local_only: 86 / 86 skipped; app47m passes).
    - 2026-12-13 impacted-tests re-check after the Kokoro fix (user: only the impacted tests): Mac Catch2 739818 / 739818
      assertions + Kokoro GPU / models subset / Kokoro speed 38 passed, 5 skipped; iPhone Kokoro GPU / models subset 38
      passed, 1 skipped. All green -> S13 done; committed + bundle exported to iCloud (no tag, user).
  - [x] docs + diaries + plan (2026-12-12 21:00-21:25): iPhone L1 per-cell results saved (perf/l1/qwen3asr-iphone-l1.jsonl),
    scorecard docs/impl-notes/qwen3-asr-iphone-l1-scorecard.md (L1 + L2 + L3), diary qwen3-asr-f16-iphone-gpu.md (L3),
    plan status S10-S13, models/qwen3-asr.md level table, speech-to-text.md perf section, details doc 'Level 3 on the
    phone', guide-details tips, worklog, time-accounting
  - [x] english-practice switch notes (library + app): docs/speech-to-text.md 'Switching an app to lokinfer's speech to text'

## iPhone Llama-3.2-1B f16 decode megakernel (K) (user, 2026-12-13; method docs/megakernels/how-to-optimize-megakernels-experimental.txt + how-to-port-transformer-model.txt + implementation-instructions.txt) — COMPLETE, user-approved 2026-12-14 (archived)

Goal (user): "implement Llama-3.2-1B-Instruct f16 MegaKernel for iPhone only ... optimize the hell out of the model";
beat the best lokinfer version (recorded iPhone 1B TPOT 19.65-22.05 ms, 6 scenarios), aiming at the estimated
theoretical limit. **COMPLETE 2026-12-14 (user: "happy with the results ... mark the experiment as complete")**; stopped because
the step is at the hardware (DRAM) limit: at most x1.04-1.06 left, not worth it vs the hoped-for NVIDIA-class 20-60 %
(docs/megakernels/theoretical-limits.md):
forward pass x1.001-1.009 vs the per-op graph at 9 contexts, E2E x0.996-1.074 (5 / 6 scenarios ahead), decode step
within x1.04 of the measured DRAM ceiling (113.3 GB/s). Experimental: own directory + library (not built by default), own "megakernels" test category (not
run by default), new result entries ("Llama-3.2-1B-Instruct f16 MegaKernel", decode only) on results.html and e2e.html.
Hand-written kernels only. docs/how-to-optimize-kernels.txt + the other optimization docs apply strongly (user). Knowledge docs in docs/megakernels/. Never mention the private project the user named
(see memory); public sources only in docs.

- [x] K0 research + knowledge docs + plan (implementation-instructions steps 1-3) — done 2026-12-13
  - Search online first: Hazy Research Megakernels (No Bubbles, Llama-1B) source + blog, ThunderKittens, Mirage MPK
    persistent_kernel source + paper, Cohere megakernel, ForgeMegaKernel, AutoMegaKernel, MegaKernel Zoo, TileRT,
    mpk-apple, lithos-metal, scratchy #118 / #150, Metal 4.1 persistent kernels / atomic_wait / forward progress
    (Apple11), A20 Pro bandwidth / SLC; ~/Downloads/megakernels-docs (public-project parts)
  - [x] research: docs folder (agent, 2,167 lines), upstream source + 15 other repos + Apple GPU facts (agent, 880
    lines), lokinfer's 1B decode path (84 dependent dispatches; C=128 20.08 ms; ~2.16 GB per step)
  - [x] docs/megakernels/: README, megakernels-explained.md, prior-art.md (37-row tricks table mapped to Apple),
    apple-gpus.md, testing-and-benchmarking.md
  - [x] plan docs/megakernels/llama3-1b-iphone-plan.md (verified vs the code: decode op contract, KV layout, certified
    head bytes, residency set + GPU addresses, bench / E2E harness entry points)
- [x] K1 infrastructure: megakernels/ dir + CMake option LOKINFER_BUILD_MEGAKERNELS (OFF) + megakernels.metallib +
  LokiHost link when ON; pytest marker `megakernels` (--run-megakernels); trivial persistent op end to end (Mac + phone)
  (done 2026-12-13: smoke op mk_smoke_gpu, 25,600 grid barriers on the phone at G = 21 x 1024, 0 errors; Mac M2 Max
  has no co-residency -> 1-group fallback; default build unchanged; plan section 8 "K1 results")
  - Search online first: CMake optional subdirectory / option-gated targets + metallib custom commands, pytest custom
    marker + addoption skip patterns, Metal persistent pipeline creation (optimizeForPersistentKernel,
    forwardProgressUsage) in metal-cpp, static-init kernel registration with -force_load on iOS
- [x] K2 A20 Pro microbenchmarks: stream bandwidth (lane interleave, threads, TGs), dependent vs independent GEMV chain
  at model shapes, counter barrier / handoff idle + under load vs dispatch boundary, co-resident TGs (register-heavy),
  staleness stress (coherent(device) / fences), register prefetch before wait -> floor + target in the plan
  (done 2026-12-13: DRAM ceiling 110-112 GB/s = GEMVs today; barrier ~= dispatch (1.70 vs 1.82 us); persistent chain +0.9 %;
  prefetch / atomic_wait no gain; lokinfer decode profiled at C=128 / 1536 / 8192 -> realistic target -3..-4 % per row,
  plan section 8 "K2 results")
  - Search online first: mpk-apple apple-gpu-probes.md, metal-megakernels m5-measurements.md, saurabhghatnekar probes.metal,
    arXiv 2610.31479 chain-bandwidth method, philipturner/metal-benchmarks bandwidth, STREAM-on-Metal kernels
- [x] K3 task bodies + per-task tests + static schedule validator (rms+GEMV slices, attention item + merge, RoPE + KV
  write, certified head screen / rescore / argmax, embedding row)
  (done 2026-12-13: bodies copied from the graph kernels under the same fp pragmas; every task bit for bit vs the graph at
  C = 128 / 1024 / 1536 / 4096 / 8320 + a 2-layer full step, Mac + iPhone; schedule validator + 8 fault injections;
  v0 keeps the certified head as a graph op after the megakernel)
  - Search online first: Hazy matvec / attention_partial / rms_lm_head ops, metal-megakernels ops_q4.py / ops_attn.py,
    AMK validate(), lokinfer's own decode kernels (rms-inline GEMV, attention_rope_kv, cert head)
- [x] K4 megakernel v0 (phase program, one dispatch per step): pyramid levels 1-7 at every plan context; first speed
  (done 2026-12-13: levels 5-7 bit for bit on the real weights, iPhone + Mac (token, normed row, KV, poisoned KV,
  repeats, alternating inputs, golden greedy); first speed x0.50-0.53 of the graph (37.2 / 40.4 / 42.4 vs 19.9 / 20.4 /
  22.4 ms at C = 128 / 1536 / 8320). Found: iOS kills long persistent dispatches (-> 2 layers per dispatch); graph-style
  one-row-per-threadgroup units cost ~90 us per row when persistent (-> one simdgroup per row, same bits: 138 -> 2.7 ms
  per layer); 128 GPRs from the attention body cap the grid at 14 groups. Plan "K4 results".)
  - Search online first: metal-megakernels barrier + interpreter, saurabhghatnekar chained persistent + certify,
    Hazy latency scheduler, MPK static_schedule deadlock check
- [x] K5 E2E (AFTER K6 versions beat the graph: never record E2E behind a losing forward pass): megakernel model folder, greedy E2E on the 6 scenarios + long run + soak; results.html + e2e.html rows
  (2026-12-14: forward pass recorded on results.html, card "Llama-3.2-1B-Instruct f16 MegaKernel", 9 decode contexts
  x1.001-1.009 vs the per-op graph; model folder llama-3.2-1b-instruct-mk (export_text.py --megakernel, blobs shared);
  bench/e2e/run.py engine lokinfer-megakernel (own card, graph = "per-op-graph" reference, ids must equal lokinfer's);
  chat-short quick check: same 256 ids, TPOT 19.60 vs 19.63; record #1 parked in round 2 on a hung in-process
  .coredevice.local lookup (remote._resolve now asks devicectl for the tunnel address first); record #2 lost round 2 the same way + a
  host refusing after the cool-down (run.py now relaunches it); record #3 round 2 throttled (megakernel 25-28 ms):
  stopped unrecorded; run.py iPhone path now cools before EVERY engine block + stores per-run thermal; smoke OK (chat-short 19.64 vs 19.72, ids equal); record #4 throttled too (megakernel block 23.8-27.9 ms on a
  heat-soaked phone, graph block 21-22.7): stopped unrecorded; run.py now runs lokinfer + megakernel PAIRED (both
  pipelines loaded, A/B per request, order alternating): record #5 RECORDED (e2e.html card, 12 rows, ids equal in all
  36 runs = long run + soak): x1.003 / 1.011 / 1.026 / 1.074 / 0.996 (prompt-xl LOSER) / 1.052; next: attention splits
  at long contexts (K6 v14), then re-record E2E)
  "Llama-3.2-1B-Instruct f16 MegaKernel" recorded (version v0)
  - Search online first: Hazy generate.py / bench_engines.py timing, MPK CI token gate, Forge slope timing
- [x] K6 v14 attention key splits at long contexts (E2E prompt-xl x0.996 loser, hot phone): race mk.attn_splits
  3 / 5 / 7 / 0 (graph rule, 16 at 8320) at C = 4096 / 8320, hot phone, ab_mk_iphone; a winner becomes a
  per-context rule (3 kept where faster)
  (2026-12-14: dropped: 3 / 5 / 7 / 16 splits within +-0.001 at 4096 / 8320 on a hot phone; step A/B x1.004 at 8320,
  the E2E x0.996 not reproduced; recorded loser stands)
  - Search online first: Flash-Decoding (CRFM), PersistentKV split-count occupancy, RoCoKV / vLLM split planning,
    FA3 low-head-count decode split heuristic
- [x] K6 v15 attention register double buffer (mk.attn_pf): isolation showed attention streams ~106 GB/s vs the GEMV
  phases' ~111 (mask 61: 2.70 ms at C = 8320, 0.18 at 128); next 8 keys loaded before the current keys' math
  (2026-12-14: dropped: x1.002 / 1.002 / 0.998 at 128 / 4096 / 8320 vs the default's ~x1.005 at long contexts)
  - Search online first: FlashInfer KV layout (NHD vs HND: no fp16 difference), FreeKV, Hazy no-bubbles attention,
    Cohere ragged attention tail, CUTLASS multistage / FlashDecoding++ double buffering
- [x] K7 step back (user, 2026-12-14: 'explore more ... are you even close to such a complex and advanced system?'):
  gap survey of the docs + other implementations vs our kernel, and the A20 bandwidth ceiling (is the 111.6 GB/s
  probe the real limit?) -> ranked experiment list
  (2026-12-14: ceiling confirmed by a new sweep, bench/kernels/stream_probe.mm, LokiHost --run-stream-probe: 68
  read patterns x 30 rounds, best 112.0 GB/s, the megakernel's one-simdgroup-per-row pattern 111.0 -> <= 0.9 %
  headroom; SLC ~205 GB/s up to 16 MiB. CPU + GPU together (--run-stream-mix) never exceed 113.3 GB/s: the DRAM's
  deliverable ceiling, 98 % of the inferred 115.2 GB/s spec. Theoretical TPOT bound over today's step: x1.04 measured
  ceiling, x1.06 spec. Fixed cost: empty megakernel 0.27 ms per call = host submit / wait, hidden in E2E. A
  multi-token speculative verify pass was studied and dropped by the user (an algorithm change, not a megakernel
  gain))
  - Search online first: Hazy Megakernels source, MPK, Cohere megakernel, megakernel-zoo, mpk-apple / metal
    megakernels, philipturner/metal-benchmarks, Chips and Cheese Apple GPU, MLX / llama.cpp gemv GB/s
- [x] K6+ optimization versions (split barrier, fine-grained counters, stream shape, DRAM-idle windows, context
  buckets, head in-kernel, option-D control), each: research -> change -> pyramid -> record -> diary
  (closed 2026-12-14 by the user: the decode step is within x1.04 of the measured DRAM ceiling; no more versions)
  - Search online first (per lever): Hazy "no bubbles" weight prefetch, Zoo split barrier, Cohere waves, mpk-apple lane
    interleave, metal-megakernels GEMV row policy, FlashFormer, Event Tensor (arXiv 2604.13327)
  - [x] v1 grid + threadgroup shape: mk.groups (14 recommended .. 56), 1024-thread groups holding 4x the rows,
    layers per dispatch 1-4; A/B on C = 128 / 1536 / 8320
    (done 2026-12-13: 1 layer per dispatch (x0.50 -> x0.74; finer splits no gain); per-phase cost tool
    mk.skip_phases (+ ab_mk_iphone.py --normed): O 4x / down 1.5x over their bytes = one coherent(device) load per row
    -> residual ping-pong + staged in threadgroup memory: O + down at bandwidth, x0.94-0.97 (20.36 / 21.71 / 23.63 vs
    19.84 / 20.45 / 22.38 ms); bigger grids now slower (21: 24.0, 28: 24.3 ms): the recommended 14 stays. gate/up
    at its floor once the residual is staged (x * gamma precompute: no gain, dropped); left at C = 1536 ~1.2 ms: attention
    ~1.3 vs the graph's 0.74 ms, ~96 grid syncs ~0.6 ms vs the graph's ~0.25 ms of gaps. 18/18 device tests bit for bit.)
    - Search online first: Apple recommendedPersistentThreadgroupsPerGrid docs + forum threads, Hazy SM-count grid,
      AutoMegaKernel block-size search, K2 persistent_probe (64 rows per 256-thread block = 111 GB/s)
  - [x] v2 attention (1.3 vs the graph's 0.74 ms at C = 1536) + fewer grid syncs (~96 per step, 0.6 ms); attention body registers: lean body (fewer live accumulators) or attention as its own persistent pipeline
    between GEMV dispatches; measure GPRs (prof-lokinfer metal regs) + recommended groups + step time
    (in progress 2026-12-13: an empty dispatch of n phases costs ~0.63 us * n^2 of GPU time on the A20 (Mac flat), not
    the barriers / groups / attributes / loop shape (diary); dropped, no gain: unrolled phases, last-arriver split merge,
    counter-only spin; open, <= ~0.3 ms; attention: 3 splits instead of the graph's 12 / 17 -> mk.attn_splits:
    recorded x0.976 / 0.983 / 0.981 at C = 128 / 1536 / 8320 (was x0.97 / 0.94 / 0.95); the dispatch cost
    ~0.63 us * n^2 comes from any surviving phase loop (bisect); a standalone loop probe is flat, also with a
    barrier / coherent load / store / ok in it. Closed 2026-12-13: with real work 2 / 3 / 6 phases per dispatch time the
    same (20.73 / 20.77 / 20.75 ms): the empty-dispatch quirk does not bind; committed 7b73cfd)
    - Search online first: Apple tech talks 111375 / 111431 (dynamic caching, occupancy), Hazy attention_partial,
      metal-megakernels ops_attn, lokinfer docs/kernels/attention.md
  - [x] v3 weight prefetch across grid barriers / dispatch boundaries, fine-grained counters instead of full barriers
    (in progress 2026-12-13: per-phase costs with work at their floors (diary); grid barriers with work cost 0.32 ms
    per step (18.39 vs 18.07 ms normed C = 128): the whole remaining gap. Dropped, neutral: 16 groups (worse),
    split merge in O staging, plain staging loads, 4 KB/group prefetch. Next deploy: mk.barrier_flag (the earlier
    A/B never set it: host bug; valid A/B: neutral) + mk.preload (split arrive / wait, next phase's first rows per
    simdgroup): default 18 (2 rows, not the spinning simdgroup 0): x0.979 / 0.985 / 0.984 vs x0.975 / 0.980 / 0.980;
    mk.wpre (register prefetch of the first row before staging): noise, dropped; mk.coop_tail (leftover rows by
    whole threadgroups): bit for bit, slower, dropped; 1 / 2 attention splits at short contexts: same. Graph per-kernel
    diagnosis: gate/up +0.21 ms, fixed barrier cost +0.32 ms vs the graph's idle; mk.rms_sg + mk.barrier_ar (acq/rel): neutral, dropped; mk.gu2 (2 rows per pass): gate/up slower, dropped; a grid barrier ~ a kernel boundary (~3 us) on the A20;
    exit preload (next layer qkv rows touched before a dispatch exits): -0.04 ms, default 50; idle-group
    O touches in the attention / combine phases: x0.983 / 0.989 / 0.988, default 114 -> 12 idle rows
    (3186) -0.03 ms; 1 attention split still loses. Committed a91b1e9: x0.985 / 0.989 / 0.986 at C = 128 / 1536 /
    8320; per-phase skip costs redone (layers 18.16 vs the graph ~17.87);
    longer dispatches slower (12 / 18 phases +0.2 / +0.35 ms), shorter the same (2 / 3) or worse (1))
  - [x] v4 lean GEMV rows (DROPPED, code reverted; mk.gemv_lean: R rows per simdgroup, one accumulator per row, the K2 probe's 111 GB/s layout;
    not bit-exact: tolerance + greedy-golden tests): race R per phase, then record. 2026-12-14: lean rows alone = the
    bit-exact rows (2222) or slower; mk.direct_x (x read in the K loop / held in registers) much slower; G = 7 slower:
    v4 dropped (code reverted). Next: grow the K2 probe toward the layer one feature at a time to find the 0.3 ms
    - Search online first: llama.cpp kernel_mul_mv_f16 N_R0, MLX gemv rows per simdgroup, K2 persistent_probe
    - Search online first: Hazy "no bubbles" loader warps, MPK cross-task pipelining, mpk-apple prefetch probes
  - [x] v5 tooling: megakernel feature ladder probe (bench/kernels/mk_ladder_probe.mm, LokiHost --run-mk-ladder): the
    K2 chain at 8 real layers, features added one at a time (1 row / simdgroup, SwiGLU pairs, slice arithmetic,
    threadgroup staging, rmsnorm, 2 extra barriers / layer) at G = 7 / 14 -> the step that costs, then fix it in the
    megakernel
    2026-12-14: staging x (+ its threadgroup barrier) is the cost: +0.9 ms per 8 layers vs K2's in-place float reads;
    other features ~free. In-place coherent reads are 7x slower when the GEMV is written inline in the op loop and
    full speed (8.72) when it is a called function (bisected: K2m72). Next: in-place rows at 1 row / simdgroup and
    with the slice arithmetic, then x as floats in place in the megakernel (no staging, bit-exact)
    Result: one row per simdgroup in place hangs the GPU; the K2 layout with every feature (KF) runs 8.74 / 8.79 vs
    staged 9.51 / 9.41 per 8 layers -> v6 = the megakernel's GEMVs in the KF form
  - [x] v6 in-place K2-layout GEMVs (DROPPED 2026-12-14: normed C = 128 inplace 18.41 at G = 7 / 18.52 at G = 14 vs
    exact 18.20; per-phase = exact's; not bit-exact; code reverted; lessons in the diary) (x as floats in place, 8 weight rows / simdgroup, called functions, rmsnorm per
    simdgroup, SwiGLU 4 + 4, preload touches kept; tolerance + greedy-golden tests): implement, test pyramid, race
    vs v3 at C = 128 / 1536 / 8320, record
    - Search online first: llama.cpp kernel_mul_mv_f16_f32 (N_R0 rows per simdgroup, float x), MLX gemv
      (rows per simdgroup / threadgroup, x in registers), Metal coherent(device) loads + compiler scheduling
  - [x] v7 work-phase throughput, not syncs: bounds at C = 128 normed (2026-12-14): all work, no grid barriers 18.05,
    no work 1.27, exact v3 18.20 -> barriers cost only ~0.15 ms; the work itself is above the graph's layers
    (~17.9; gate/up 9.83 vs graph 9.66). v2 already lost the combine merge (21.78 vs 21.62). First experiment:
    exact row functions (mk_rmsi_row / mk_gemv_res_row) noinline instead of always_inline (same bits; the ladder
    probe's fast rows were real calls) -> noise (full x0.986 / 0.990 / 0.986), dropped. Next: per-phase isolation
    inside the real kernel: down 110.9 GB/s (= graph), gate/up 108.2 (graph 111.1: -0.27 ms on its own). Next: xg =
    x * gamma precomputed once per rmsnorm phase -> isolated gate/up -0.12 ms, full step no gain: dropped. Next: the
    head inside the megakernel + next-step weight prefetch into the SLC during the head's low-DRAM tail (lever 6)
    - Search online first: CUDA programmatic dependent launch (cudaGridDependencySynchronize, TensorRT-LLM weight
      prefetch in the previous kernel's tail), A19 / A20 Pro SLC size + replacement policy, Hazy megakernel next-weight
      prefetch during attention
    - head measured (prof --dispatch-times): screen 1.966 ms (104.9 GB/s), select / rescore / argmax 26 us -> the low-DRAM
      tail is too short for SLC prefetch (<= 0.03 ms): head lever closed. Now: dynamic rows (mk.preload + 4096: rows
      past the static prefix claimed from a per-phase atomic counter, the hardware scheduler's balance; same bits)
    - Search online first: persistent-threads atomic work queues (Atos arXiv 2112.00132, GPU butterfly counting
      arXiv 2601.17707), atomic-counter contention (AsyncSparse arXiv 2604.17834), Stream-K tail balance
    - dynamic rows neutral (18.136 / 18.152 vs 18.152 / 18.153), barrier spin timeout check (skeleton -0.06, step 0),
      attention-body registers (noattn = control at 14 groups; 28 groups 21.5): all dropped. Now: distance-1 row
      prefetch (mk.preload + 8192: touch the next row before computing the current; same bits)
    - Search online first: NVIDIA GPU memory prefetching blog (rolling prefetch), SAGE arXiv 2610.14745 GEMV
      double-buffering, CUTLASS multistage pipelines
    - row prefetch: +0.57 ms (consumed at once) / +0.72 ms (deferred) -> dropped. Back to research: Apple GPU memory
      system (outstanding requests, caches), peak-streaming patterns, persistent vs short threadgroups
    - Search online first: philipturner/metal-benchmarks, dougallj applegpu / Asahi AGX docs, Chips and Cheese Apple
      GPU memory articles, WWDC GPU occupancy talks, Metal simdgroup_async_copy
    - research done: the persistent grid over-subscribes DRAM ~20x (Little's law ~6 KB per core vs ~128 KB), and only
      short threadgroups get the occupancy manager's throttle. Now: low-in-flight rows (mk.preload + 16384: slice loop
      rolled, same bits)
    - low in flight / + xg: ~0 in the full kernel; gate/up's full-kernel marginal does not depend on the row code.
      Phases sum 0.68 ms below the graph's kernels; the ~0.94 ms of transitions (~10 us each) is the gap. Now:
      measure one transition under streaming (mk.preload + 65536: an extra barrier mid gate/up)
    - measured: ~5.6 us per transition vs ~2.6 us per hardware kernel boundary: 96 x 3 us = the whole 0.29 ms gap
  - [x] v8 data-as-sync (dropped: neutral): activations stored as (f16 | epoch << 16) words with one atomic store; consumers' staging
    polls the words (no fence / counter / arrival round trips); ping-pong buffers; bit-exact; GEMV -> GEMV transitions
    first, then attention / combine
    - step 1 (O -> gate/up -> down, 32 barriers / step removed): implemented behind mk.preload + 131072; Mac 51/51 on + off,
      new test_step_v8_tagged_sync 3/3 (bug found: xs WAR without the barrier); phone 5/5 bit-exact
    - result: tags +0.014 ms, removing the barriers +0.02 (normed C = 128): the barrier mechanism is not the cost,
      the dependency drain is -> dropped, reverted
  - [x] v9 row placement / groups / dispatch length (dropped): sg-major rows +0.12, block rows +0.07, tail-only
    spread +0.026, G = 16 not co-resident, phases per dispatch 6 stays (1: +0.17, 12: +0.21)
    - Search online first: CUTLASS persistent / Stream-K, wave quantization, SplitK (arXiv 2402.00025), megakernel
      residency (arXiv 2611.00495)
  - [x] v10 the A20 coherent-store loop penalty: a store through a coherent(device) pointer anywhere in the phase loop
    costs ~0.63 us x n^2 per dispatch (bisected 2026-12-14; v2's pXX variants were confounded by unguarded O / down
    bodies). Fix: plain-pointer stores + coherent reads, one dispatch per step (mk.phases_per_dispatch 96). Mac 54/54;
    phone 24 passed; full step x0.997 / 1.001 / 0.997 (C = 128 / 1536 / 8320), committed 61e4cfe. Re-tune under v10
    (mk.preload variants, attention splits 2 / 4): defaults unchanged
    - Search online first: Apple forums on Metal loop slowdowns / preemption, MSL spec coherence (4.8), field reports
      on plain stores across threadgroups (arXiv 2610.31479, M1 Pro vs A17 Pro), megakernel residency (arXiv 2611.00495)
    - Search online first: NCCL LL / LL128 (prims_ll.h, prims_ll128.h), TensorRT-LLM lamport one-shot all-reduce
      (readiness detected from the data), Metal memory model (MSL spec atomics, coherent(device)), Apple forum
      threads 756663 / 771118
    - Search online first: Blender Cycles Metal inlining policy commit (rB2b88ee50fb7), Apple forum threads on
      Metal function calls / noinline cost, llama.cpp + MLX GEMV row loops (x in registers), CUDA last-block /
      Hazy counters (sync lever, small here)
  - [x] v11 raw residual out + rmsnorm folded into the certified head (mk.final_norm = 0): bit for bit, full step
    neutral (19.944 / 20.374 / 22.487 vs 19.948 / 20.387 / 22.483 ms) -> dropped, reverted. Bounds after v10 (normed
    C = 128): all work without barriers 17.81, with 17.94, no work 0.28 / 0.63 -> layers stream at ~111 GB/s (ceiling
    111.6); 5-bit head screen studied (p99 47k survivors: parked), screen ALU / rows-per-simdgroup prototypes: noise
    - Search online first: certified / bounded top-1 screening (Loopy arXiv 2610.05265, FlashSampling arXiv
      2603.15854), FasterTransformer / Marlin 0x6400 int -> half conversion, philipturner/metal-benchmarks
  - [x] v12 certified LM head inside the persistent dispatch (screen -> select -> rescore -> argmax as megakernel
    phases, bit for bit with the graph's token; removes 4 dispatch boundaries, screen streamed by the persistent grid)
    (done 2026-12-14, default mk.head = 1: -0.10 / -0.10 / -0.11 ms -> full step x1.002 / 1.007 / 1.002 of the graph;
    Mac 59/59, A20 head + golden tests 10/10)
  - [x] v13 widen the lead: preload touches into the head (the last layer's barrier windows touch the first code rows),
    then the remaining bounds (barriers 0.14, streaming 0.11 ms vs the 111.6 GB/s ceiling)
    (dropped 2026-12-14: within 0.01 ms; the step is at 98.6 % of its DRAM floor (19.82 vs 19.55 ms at C = 128), the
    head at its floor (1.88 vs 1.85); forward pass ahead of the graph at every context -> K5 E2E unblocked; next
    E2E-level lever: several tokens per megakernel launch (method doc idea; prior art: token loop on the GPU))
    - Search online first: CUDA programmatic dependent launch / weight prefetch in the previous kernel's tail
      (TensorRT-LLM), Hazy "no bubbles" next-instruction weight loads, NVIDIA memory prefetching blog
    - Search online first: Hazy llama megakernel lm_head / argmax ops, MPK in-kernel sampling, FlashSampling (arXiv
      2603.15854: argmax fused into the LM-head matmul), lokinfer lk_f16o_cert_* kernels

## Gemma 4 31B QAT UD-Q4_K_XL port, Mac GPU (G4) (user, 2026-12-14 22:40)

Model: unsloth/gemma-4-31B-it-qat-GGUF / gemma-4-31B-it-qat-UD-Q4_K_XL.gguf (17.3 GB), Mac GPU only. Forward-pass port
per docs/how-to-port-model.txt steps 0-16, including 14-15: "optimize the hell out of this model and beat the fastest
reference frameworks". Plan + notes: docs/impl-notes/gemma4-31b-port-plan.md. Levels in order: L1 kernels at every
shape -> L2 forward pass. Memory: one 17 GB model job at a time, never hold the weights twice (Mac 32 GB, GPU working
set 26.8 GB).
Exit criteria (user 2026-12-15 09:00: forward pass only, NO Level 3 E2E in this task): L1 kernels win at every
forward-pass shape + L2 forward pass #1 vs the fastest reference on every recorded case, near the measured ceilings,
all tests green, step 16 doc sweep; "done" only when the user reads the recorded page and agrees.
Status 2026-12-17 08:51: the user read the recorded page (lokinfer #1 on 8 / 8, 1.17-1.91x) and declared the perf
goals reached ("no need to improve perf"). 09:23: stabilized: full Mac test suite green (Catch2 95 passed / 2 skipped, lit
30, pytest 15938 passed / 4009 skipped, EXIT 0), final doc sweep done. G4 closed.

- [x] G4.0 todo list + dashboard (this section, perf/todo.json)
- [x] G4.1 study the model (config, transformers modeling_gemma4.py, llama.cpp gemma4 graph, GGUF tensor list)
      Search online first: HF gemma-4 model card + blog, transformers modeling_gemma4.py, llama.cpp src/models gemma4,
      unsloth UD-Q4_K_XL docs (tensor quant mix), Gemma 3 tech report (sliding / global, QK norm).
- [x] G4.2 PyTorch reference of the exact GGUF model (dequantized GGUF weights, per-layer upcast, like the Llama GGUF port)
      Search online first: gguf-py dequant (Q4_K / Q5_K / Q6_K / Q8_0 / IQ*), llama.cpp gemma4 conversion
      (convert_hf_to_gguf.py Gemma4 class: norm +1?, k_eq_v, layer_output_scale), docs/impl-notes/llama3-gguf-port-plan.md.
      Done 2026-12-14: the file is ALL Q4_0 (411 matrices incl. the tied embedding) + F32 norms; models/gemma4/reference_gguf.py
      (transformers' Gemma 4 text model on on-the-fly Q4_0 dequant, bit-equal to gguf-py); greedy 'Paris<turn|>' = llama.cpp
      master = MLX on the converted checkpoint (bench/models/gguf_q40_to_mlx.py: same weights, affine 4-bit g32).
- [x] G4.3 ops list + online research per op (GGUF quant GEMV / GEMM, attention D=256 window 1024, D=512 global,
      QK / V RMSNorm, proportional partial rope, gelu-tanh GLU, softcap LM head)
      Search online first: llama.cpp ggml-metal.metal (mul_mv_q4_K, flash_attn_ext D=512), MLX sdpa_vector, Metal FA D=512 issues.
- [x] G4.4 shapes: prefill 16 / 128 / 512 / 2048 (2048 crosses the 1024 window), decode C=128 / 1024 (window edge) /
      4096 / 16384 (sliding layers capped at 1024, global KV 2.7 GB); f16 activations
- [x] G4.5 golden data (docs/correctness-testing.md): torch f16 MPS greedy + float64 CPU G-true / G-f16w at sampled
      rows, ~/.cache/lokinfer/gemma4/ref/q4_0_31b_{short,medium,long}.npz; 0 f16-vs-f64 argmax flips, min gaps
      0.076 / 0.038 / 0.306 (54 min, 2026-12-14 22:56-23:51)
- [x] G4.6 reference frameworks recorded on results.html (llama.cpp Metal, MLX / mlx-lm): 16 rows 2026-12-15 00:51;
      prefill 16 / 128 / 512 / 2048 llama.cpp 160.9 / 1040.0 / 4512.9 / 19558.8 ms (MLX 320.7 / 1723.5 / 6634.6 /
      25896.9); decode C=128 / 1024 / 4096 / 16384 llama.cpp 84.9 / 86.4 / 97.1 / 156.8, MLX 100.4 / 102.4 / 67.7 (?) /
      111.8 ms (both greedy = golden). Fastest: llama.cpp everywhere but decode 4096 / 16384 (MLX).
      Search online first: llama.cpp gemma4 Metal perf issues, mlx-lm gemma4 support, Ollama / LM Studio gemma4 31B Mac tok/s.
- [x] G4.7 basic implementation + op tests (tests/kernels/test_gemma4_gpu.py, 39 pass)
- [x] G4.8 E2E model correctness test (vs golden): opt 5 / 5 pass (--run-long, 107 s; logits rms 1.53x / 2.86x
      torch f16's, bound 4x); basic short to run once with the full suite
- [x] G4.9-10 fused kernels: Q4_0 = bits 40 of the 4/8-bit family (GEMV, GeGLU, few-row, steel, split-K, LM head,
      scaled embedding), qkv_norm_rope_kv_g4, postnorm_add(_rms)_g4 (next block's RMSNorm fused), attention_g4_dec
      (ring sliding cache, GS variants) + flash prefill lk_g4_attn_pf; opt model test 5 / 5.
- [x] G4.11-12 first optimization pass (L1 vs MLX in-process + llama.cpp kernels; profile the forward pass)
      - [x] decode L1 vs MLX: 8 / 9 win, qg loser fixed by the next-norm fusion (plain GEMVs); GEMV vs llama.cpp
        Q4_0 kernel 0.865-0.950 on all 9 shapes (bench/llama_compare/gemv_q40_vs_llama.swift)
      - [x] gpu.early_commit 0 (models/gemma4/runtime_options.json): decode C=128 67-70 -> 54.0 ms
      - [x] row kernels VEC path (1024 threads, half4): postnorm_add_rms 3.6 -> 2.0 ms, qkv_norm_rope 1.4 -> 0.8 ms per
        decode token; 676 kernel tests + opt model test 5 / 5
      - [x] Q4_0 GEMM vs llama.cpp mul_mm / mul_mv_mma (bench/llama_compare/mm_q40_vs_llama.swift): 23 / 24 faster;
        loser q 8192x5376 M=128 1.014 (32x32_hd 0.986)
      - [x] L1 vs MLX at every E2E shape: full re-race 03:01-03:16 after the cleanup, 72 / 72 cells win (ours / MLX,
        GPU time, dependent chains): projections 16 / 128 / 512 / 1024 rows 36 / 36 (0.47-0.98; closest q 128 0.983,
        qg 128 0.962), decode 9 / 9 (0.47-0.97; closest oq 0.970), sliding attention 9 / 9 (0.25-0.93), global
        attention 9 / 9 (0.19-0.97; closest 1024@1024 0.966, 128@0 0.949, 1@128 0.927). Table: diary 03:16.
        Search online first: causal block skipping in unfused attention GEMMs (MLX sdpa unfused path, llama.cpp
        flash_attn_ext tiles), Apple GPU float vs half simdgroup MMA throughput.
      Search online first: llama.cpp kernel_rms_norm_mul_add / kernel_norm vectorization (float4, ne00_4), MLX
      rms_norm "looped" vs single-pass kernels (rms_norm.metal, N_READS 4), Apple GPU latency of strided loads.
- [x] G4.13 results.html entries + homepage shapes (L2: lokinfer opt rows, bench_gemma4.py --record, A B A B vs the fastest reference)
      - [x] L2 record 03:18-03:35 (perf/summary.json): lokinfer best on 8 / 8 cases. prefill 16 / 128 / 512 / 2048
        +17.7 / +13.3 / +14.8 / +18.7 % vs llama.cpp; decode C=128 / 1024 +34.7 / +9.8 % vs llama.cpp, C=4096 +23.7 %
        vs MLX (cool A B A B: ours 64.8 / 78.2, MLX 95.8 / 96.7; MLX's old 67.7 row was an outlier), C=16384 +17.0 % vs
        MLX. Decode rows C=128 / 1024 / 16384 taken hot (pressure 2).
      - [x] G4.14-15 widen the margins (closed 2026-12-17 08:51: the user declared the perf goals reached on the recorded
        page, lokinfer #1 on 8 / 8, 1.17-1.91x vs the best reference; stop perf work, stabilize). 03:48 cool re-records (one card per session, mac_wait_cool): decode C=128 51.1
        (+66 %), C=1024 77.2 (+12 %), C=4096 78.2 (+24 %), C=16384 76.3 ms (+46 %). Variance = GPU clock after a long
        prefill (885-1040 MHz vs 1398; diary 03:36). Open: C=1024 slower than C=16384 (defect, per-op profile queued);
        L1 race dequant + f16 GEMM at 1024 rows (f16.q8_direct_max_rows 512; MLX issue #3251).
      - [x] decode GEMV exponent nibble decode (f16.q40_gemv / _geglu "4x4h"): counters gate|up GEMV ALU util 57 %,
        buffer read limiter 86 %, issue-bound at the sustained clock; decode 3.3 -> 2.1 instructions per weight
        (kernel 362 -> 320, GeGLU 647 -> 553). L1 04:09: 8 / 8 decode cells faster (1-2.5 %) -> default 4x4h;
        tests 676 + model opt 5 / 5. L2 A B A B: C=128 -1.7 %, C=1024 -7 %. Cool re-record 04:20-04:30 (page):
        decode C=128 / 1024 / 4096 / 16384 = 50.6 / 74.5 / 75.3 / 67.2 ms = +67.8 / +15.9 / +28.3 / +66.3 %.
        Page 04:31: best on 8 / 8, weakest prefill 128 +13.3 %, prefill 512 +14.8 %, decode C=1024 +15.9 %.
        Rejected 03:55: dequant + f16 GEMM at 1024 rows (within noise). C=1024 "defect" = clock drift (62 -> 75 ms).
      - [x] prefill margins (page: prefill 128 +13.3 %, 512 +14.8 %): prefill 128 = 98 % Q4_0 GEMMs at ~7.9 TF/s (f16
        ceiling ~9.5); 64-row tiles dequantize each weight tile twice at M = 128. L1 race of the existing 128x64 tile
        (f16.q8_tile_big) on q / qkv / gateup / mlp / oq / og at 128 / 512 / 1024 rows: rejected (same-session A B A B
        flat or worse); GeGLU GEMM M=128 counters ALU 88 % (MMA + dequant, near this design's roof). HX LM head
        rejected (f32 tolerance).
        Search online first: quantized GEMM tile shapes on Apple GPUs (llama.cpp mul_mm 64x32, MLX qmm_t, metalSPARSE
        P-GEMM 64x64), dequant-once-per-tile designs.
        Search online first: Apple GPU decode run-to-run variance (clock states, SLC), llama.cpp / MLX decode
        variance reports, residency-set behaviour under swap.
      Search online first: llama-bench -ub (prefill chunk parity), mlx-lm generate timing, forward-pass fusion ideas (diary 03:10).
      - [x] prefill 128 wave fill (05:05; split-K REJECTED 05:17: og 5512 -> 5729 / 5782 us, mlp 10533 -> 11034 /
        11546, q 1465 -> 1498 / 1496 at targets 336 / 672): at M = 128 the o / down GEMMs (N 5376) run 168 64x64 tiles on 30 cores
        (~7.4 TF/s, the weakest ops; q 7.7, gate|up 8.4). Screen: split-K (f16.q8_splitk 336 / 672) on og / mlp / q
        at 128 rows, ARMS in one recording (queued after the test suite). Research 05:00 (agent): dequant ~5 % of the
        GEMM's ALU (no Q4 GEMM on Apple7/8 beats the f16 one anywhere); half accumulators +2-6 % but lossy (Llama
        diary 12-01: acc16 error 7x f32 -> user's call, stays opt-in); llama.cpp mul_mm 64x32 float acc, MLX qmm 32x32.
        Search online first: split-K / stream-K for small-M GEMM on Apple GPUs (MLX steel splitk rule, llama.cpp #27441
        skinny tiles + split-K), wave quantization.
      - [x] split GeGLU float-output GEMM: half dequant + aligned variant (f16.q40_f32_hd, 05:17-05:31): Q4_0 loader
        costs 7-8 % vs f16 at the same shape; the split GeGLU used the float-convert, edge-checked kernel. L1 A B A B:
        gateup / mlp 128 / 512 / 1024 all faster (1-3 points vs MLX, gateup 1024 -3 %); tests 601 + model opt 5 / 5.
        L2 A B A B 05:32-05:43: prefill 128 -0.7 %, 512 -1.8 % -> default. Re-recorded 05:45-05:52: prefill 128 906.1,
        512 3862.8, 2048 16479.8 ms.
        Search online first: llama.cpp CUDA MMQ gate+up fusion (GLU in the write-back), metal-benchmarks conversion rates.
      - [x] fused GeGLU GEMM with a split B tile (05:47 design; 06:07 built: lk_q40_gemm_gu_geglu, L1 512 / 1024 rows
        -2 / -2.5 % vs the split path, 128 tie -> default min rows 512; tests 682 + model 5 / 5; L2 A B A B 06:10-06:24:
        prefill 512 -2.4 %, 2048 -2.6 % -> kept; re-record of 512 / 2048 next): one 64x64 tile = 32 gate rows + 32 up rows (loader
        row base N + c for the upper half), the up simdgroups pass their accumulators through threadgroup memory, the
        gate ones apply the GLU and store 64 x 32 halves: no float [M, 2N] round trip, no extra dispatch, no layout
        change (decode GEMV untouched). Upper bound: GeGLU 1024 rows ~56 ms vs plain same-shape 54.0 ms (~4 %).
        Search online first: llama.cpp CUDA MMQ gate+up fusion (GLU in the write-back, ggml-cuda mmq.cuh), arXiv
        2607.02521 (Kernel-2 [M, 2N] blocks), CUTLASS dual-GEMM (B0 / B1 in one mainloop, epilogue combine).
      - [x] 32x32x64 tile for down at 128 rows (06:24): rejected (mlp tie, og 0.950 -> 0.994).
      - [x] re-record prefill 512 / 2048 with the fused GeGLU (06:27-06:32): 3747.9 / 15664.4 ms (+20.4 / +24.9 % vs
        llama.cpp); page best 8 / 8. Weakest now: prefill 128 +14.8 %, decode C=1024 +15.9 %, prefill 16 +17.7 %.
      - [x] 32x32 tiles at 128 rows on og / mlp (f16.q8_big_min_rows 129): rejected 06:34 (mlp 0.917 -> 1.003, og 0.953 -> 0.994).
      - [x] research round (06:35, agent): 128-row Q4 GEMM efficiency on Apple GPUs + decode clock after long prefills.
        06:42 32x64 tile (llama.cpp shape) rejected (more threadgroups lost every time: not the wave tail). 06:43
        powermetrics: decode after a long prefill = P8 requested, 653-883 MHz actual -> power / thermal limiter, lever =
        fewer instructions per token. 06:51 decode GEMV -8 zero point folded into the step offset (320 -> 317 / 553 ->
        546 instructions; L1 unchanged at full clock) committed 5fd4436.
      - [x] decode re-records after the fused GeGLU (its untimed prefill) + GEMV fold (06:56-07:01, cool start each):
        C=1024 74.5 -> 69.27 ms (+24.7 % vs llama.cpp 86.4), C=4096 75.3 -> 74.26 ms (+30.2 % vs MLX 96.7).
      - [x] threadgroup swizzle for the Q4_0 GEMMs (07:00, llama.cpp PR #27529): not built. Weight traffic is ~31 GB/s
        at 128 rows and ~34 GB/s at 1024, against ~400 GB/s of DRAM bandwidth, so there is nothing to save (diary).
      - [x] 07:03-07:08 per-op profile of prefill 128 (hot): GEMMs 1144 of 1167 ms (98 %): gemm 620 ms (180x),
        GeGLU 524 ms (60x); attention 9, norms 8, LM head 3, gaps 3 ms. Only GEMM tile efficiency / energy is left.
        Back-to-back calls throttle 924 -> ~1250 ms (diary). Research agent (07:04) on small-M Q4 GEMM efficiency
        running.
      - [x] host-side overhead at prefill 16 (07:03-07:10): wall over GPU span median ~2 ms; rare 150 ms host stalls in
        both arms of a gpu.keep_alive_s 0 A B A B (2.1 / 2.5 / 2.1 / 2.1 ms) -> not the heartbeat, not a lever.
      - [x] shift-free Q4 nibble decode lk_q4_nib8 (07:10-07:15; research agent 07:04: 32-bit shifts quarter rate on
        Apple7/8, metal-benchmarks; llama.cpp keeps high nibbles in place): high nibble under 64.0h's exponent
        (0x5400) = 64 + q exactly, 1 shift per word instead of 3, bit-identical. Loader (all Q4 GEMMs) + few-row
        kernel. Tests q40 + q4 1798 passed. Race NEW / OLD / NEW / OLD builds 07:15-07:22: 16 rows (few-row kernel)
        gateup 0.796 vs 0.817 / 0.839, mlp 0.807 vs 0.830 / 0.831 (-3 %); tiled loader at 128 / 1024 no gain ->
        few-row kernel only. Tests 1798 + model opt 5 / 5 (--run-slow). L2 prefill 16 A B A B 07:36-07:45: 132.77 /
        132.69 vs 136.67 / 136.76 ms (-2.9 %) -> kept. Re-recorded 08:00 (cool): prefill 16 132.72 ms
        (+21.2 % vs llama.cpp 160.9; was 136.7, +17.7 %).
        Search online first: philipturner/metal-benchmarks per-core-cycle table, llama.cpp dequantize_q4_0 /
        mul_mv_mma.metal high-nibble handling.
      - [x] few-row kernel: simdgroup_half8x8 operands with a float accumulator (07:46; llama.cpp kernel_mul_mm /
        mul_mv_mma use half A / B + float C): today every weight and activation is converted half -> float per MMA.
        Half x half products are exact in float, so results should match. Mode 2 (half weights + activations) tests
        1798 passed. Race 07:50-07:58 (modes 0 / 1 / 2 x 2, 16 rows): identical to the us in every mode -> REJECTED,
        reverted (the compiler folds the conversions).
        Search online first: llama.cpp mul_mv_mma.metal (PR #29869 / #30065), Metal spec simdgroup_multiply_accumulate
        mixed types, metal-benchmarks conversion rates.
      - [x] 08:02-08:06 prefill 128 tile / pipelining options exhausted on this design (128x32 already lost: q 1.117;
        double buffering lost in the f16 diary); tooling: prof-lokinfer metal regs / lines fail on function-constant
        GEMMs since a toolchain update (parked, diary); runtime inspector now specializes bool constants (c3f7f0f).
        Decode attention already ~336 GB/s in chains (not a lever). docs/models/gemma4.md results table updated.
      - [x] 08:06-08:10 research agent: lossless energy-per-token levers under the power limiter (CPU / GPU shared budget,
        DRAM vs SLC energy, sustained-mode settings in llama.cpp / MLX).
        Search online first: Asahi power-management notes, powermetrics, metal-benchmarks power notes, arXiv M-series
        LLM energy measurements.
        Result: none actionable (diary): decode after a long prefill is held by the die-temperature controller;
        lossless levers already applied; lossy ones (half accumulation, KV quantization) stay user decisions.
      - [x] 08:09-08:32 full Mac test suite (scripts/test.sh) after the few-row decode + inspector change: pytest
        15912 passed / 4009 skipped, Catch2 95 / 97 (2 skipped), EXIT 0.
      - [x] few-row Q4_0 dequant as one exact float FMA (08:33-08:41): instructions -8 % but 62 -> 76 GPRs (4x2:
        128 + spills) -> 20-40 % slower at 16 rows. Rejected, reverted (diary).
      - [x] 08:41-08:44 16-row guard (qkv / qg / qkg / oq / head all improved vs earlier rows) + few-row vs tiled at
        16 rows (few-row 2.2-2.4x faster, kept).
      - [x] 08:45-09:06 few-row tile / simdgroup-count sweep at 16 rows -> Q4_0 NT capped at 2 at RT 2 (4x2 kernel
        94 GPRs / 512 threads vs 2x2 62 / 832): L1 q -8 %, qkg -6 %, oq -3 %, qkv -1 %, rest tie (diary). Tests q40 682
        passed; model opt 5 / 5 (08:56); L2 prefill 16 A B A B 132.88 vs 133.19 ms (-0.2 %, noise): kept, no re-record. Was: sweep (rule copied from llama.cpp's mul_mat few-row
        path: NT 4 -> halved, NSG 16 / 8); autotune by budget over (NT, NSG) per shape.
        Search online first: llama.cpp ggml-metal-ops.cpp few-row nsg / nr0 selection, MLX qmv / qmm small-M
        dispatch, Apple occupancy vs threadgroup size notes.
      - [x] 09:06-09:09 prefill 128 research pass (agent: MLX qmm_splitk / tile rule, MFA 48x48 + async copy,
        llama.cpp concurrency / grid order, Stream-K): every lever already raced and lost at 128 rows or does not fit
        (48x48 pads to 144 rows); prefill 128 at ~93 % of the f16 GEMM ceiling, gap = Q4_0 dequant ALU (diary).
      - [x] 09:09-09:10 48x48 Q4_0 tile (f16 48x48 lost on this chip; +33 % dequant per MMA) and lower-instruction
        decode GEMV (already one shift per 8 nibbles; rest = f32 dot converts) closed without a race (diary).
      - [x] 09:10-09:18 fresh online research pass (agent): converts already folded (disassembly), offset fold and 8-simdgroup
        tile already ours / raced; left: byte loads into 16-bit lanes (load unit does the >> 8) in the decode GEMV.
      - [x] REJECTED 22:53 (tie, L2 decode C=4096 hb 74.17 vs h 74.02 ms means) 09:18 decode GEMV byte-lane loads: lk_q40_gemv_ks_4x4hb (+ _geglu; f16.q40_gemv / _geglu = 4x4hb, opt-in):
        packed_uchar4 -> one `device_load i8 xyzw` into 16-bit halves, bfeil 12 -> 4, loads 13 -> 17, GPRs 44 -> 50
        (same 1024 class; geglu 74 -> 78, 640); tests 42 passed; L1 ARMS og / oq / mlp rows 1: tie at full clock
        (275.5 / 277.1, 144.0 / 144.9, 516.0 / 519.3 us); L2 decode C=4096 A B A B (dropped clock) started 09:25, PAUSED 09:31 by the user, RESUMED 2026-12-16 22:41 (user: "optimize all night"; rerun
        scratchpad-style hb_l2: 2 rounds hb / h, mac_wait_cool before each, LOKINFER_F16_Q40_GEMV(_GEGLU)=4x4hb). Code uncommitted.
        Search online first: dougallj applegpu device_load formats (8-bit into 16-bit), metal-benchmarks shift cost.
      - [x] REJECTED 22:57 (only 16@0 -7 %, 128@0 tie, 512+ +4-6 %; diary) sliding flash prefill BK 8 (lk_g4_attn_pf_hd256_g2_bk8, g4.pf_bk256 = 8): halves the 12.5 KB threadgroup
        tile (2 -> up to 4 threadgroups per core), the lever that won for global bk 8 (128@0 1.071 -> 0.958). Targets the
        thinnest L1 cells g4as 128@0 0.928, 16@0. Built 22:54 (LK_G4_PF(256, 2, 8), g4.pf_bk256 = "8"; Metal toolchain re-downloaded), attention tests
        36 passed with bk 8; L1 ARMS g4as 16 / 128 / 512 / 1024@0 / 1024@1024 running 22:55.
        Search online first (22:42): llama.cpp FA (NQPSG 8, NCPSG 64, device K / V = our rejected pf_dev design),
        metal-flash-sdpa hd 256 support, MFA block tables (no hd 256 small-query data).
      - [x] REJECTED 23:20 (L2 prefill 2048 auto 16240 vs default 15736 ms means, +2.7 %) swizzled Q4_0 GEMM grid as an ENERGY lever (f16.q8_swizzle = auto, opt-in): prefill 512 / 2048 run
        power-limited (43 W, 1220-1246 MHz); without swizzle each 64-row tile re-reads the weights from DRAM (16x per
        1024-row chunk, ~34 GB/s, roughly 5 W at ~20 pJ / bit); swizzled M tiles of one weight column run together.
        The 07:00 rejection was a bandwidth argument only, never measured under the power limit. Q4_0 tests 682 passed
        with auto; L1 ARMS gateup / mlp / og 1024 23:01-23:06: hot machine, mixed (4 / 6 pairs auto), no clear
        regression; L2 prefill 2048 A B A B running 23:06.
        Search online first (22:58): llama.cpp PR #27529 (threadgroup swizzle, +5-22 % M1 Max), Apple M2 Max LPDDR5
        400 GB/s (no published DRAM energy figure: measure).
      - [x] 23:21-23:25 (all five ideas already in the code, tried, or off-policy; diary) broad online research pass (agent): forward-pass / system-level lossless levers (weight repacks at
        load, kernel overlap, SLC prefetch of the next layer, LM head, Gemma-specific structure, 2025-2026 llama.cpp /
        mlx-lm Gemma PRs) after 3 local rejections tonight (hb GEMV, sliding BK 8, swizzle).
      - [x] 23:25-23:36 71 / 72 win (diary table) L1 scorecard refresh (72 cells, l1_batch.sh dec / proj / attn): kernels changed since 12-15 03:16 with
        guard races only; any cell that lost its lead becomes the next target.
      - [x] (closed 23:51, rejected) post-norm with every device load before the first reduction: per-kernel profile
        tie (diary).
      - [x] (closed 00:09, kept) decode: q / k / v norms + RoPE + new cache row folded into the decode attention kernel
        (attention_qkv_g4_dec_f16_gpu, qkv_norm_rope_kv_g4 skip_t1; -60 dependent dispatches per token). Tests 10 / 10,
        kernels 85, model 5 / 5; L2 decode C=128 49.59 / 50.16 vs 49.95 / 50.35 ms (-0.5 %).
      - [x] (closed 00:12) 8 / 8 win (0.46-0.80) L1 cell for the fused decode op (ours attention_qkv vs MLX rms_norm +
        rope + cache update + sdpa), 1@128 / 1024 / 4096 / 16384, sliding + global (g4asq / g4agq).
        Search online first: mlx-lm gemma4 attention (rope variants, KVCache / RotatingKVCache update_and_fetch).
        Search online first (23:45): llama.cpp ggml-metal-fusion.cpp + PRs 14596 / 15929 (fusion = fewer dependent
        dispatches), bloomery issue 593 (M1 Pro ~2.1 us per dependent dispatch), MLX issue 3313.
      - [x] (closed 00:29, kept) sliding decode attention at a full window: 208 keys per split (5 splits) instead of
        128 (g4.dec_full_split_keys): L1 g4asq 1@1024 / 16384 -8 %; 256 / 384 keys keep 128 (208 there +7 / +4 %).
        Search online first: MLX sdpa_vector_2pass block counts (issue #3302), llama.cpp flash_attn_ext_vec nwg.
      - [x] (closed 00:48, kept) global decode attention: 15 splits = 60 threadgroups (2 per core) at every context
        (g4.dec_min_splits 1,15, g4.dec_split_keys 128,0 = no cap): L1 g4agq 1@512 / 1024 / 4096 / 16384 -17 / -23 /
        -22 / -9..-21 %, 128 / 256 tie; few rows keep the old rule. L2 decode C=16384 A/B next.
        Search online first: MLX sdpa_vector_2pass block counts (issue #3302), llama.cpp flash_attn_ext_vec nwg.
      - [x] (closed 01:51, rejected) prefill 2048: dequant + f16 GEMM above 1024 rows (f16.q8_direct_max_rows 1024):
        L1 within ~1 %, L2 3 pairs -2.0 / -0.1 / +0.4 % (noise).
      - [x] (closed 02:06, rejected) prefill 2048: 128x64 Q4_0 tile (f16.q8_tile_big) under the power limit: L2
        +0.6 / +0.3 % (15987 / 15891, 16124 / 16082 ms). Parked: 64-key D 256 flash prefill (<= ~1.5 % at 2048).
      - [x] (closed 02:18, rejected) prefill Q4_0 GEMM with register weights (lk_q40_gemm_wr 2x8 / 2x4 / 1x8; no W
        staging, A staged [m][k] then k-major): L1 qkv / oq / og 4-15 % slower up to 1024 rows, tie at 2048; 2x8 91
        GPRs (576 threads). Code removed.
        Search online first (01:56 agent): llama.cpp mul_mm.metal, MLX quantized.h affine_qmv_mma, MFA
        GEMMKernelDescriptor, metal-benchmarks, Turner no-threadgroup-memory GEMM gist.
      - [x] (closed 02:23, recorded) decode C=1024 / 4096 re-measured with the fused decode attention + split
        rules: 66.59 / 73.89 ms (was 69.27 / 74.26).
      - [x] (closed 02:50, kept) sliding prefill attention on the blocked score + P V path (g4.pf_blocked256 1024 rows,
        pos + T > window): L1 g4as 1024@1024 0.77 -> 0.62, 2048@0 0.56 -> 0.48 (512@0 / 1024@0 keep flash); L2
        prefill 2048 -0.8 % in 2 clean pairs (one reversed); tests 88 + model 5 / 5.
      - [x] (closed 02:52, rejected) Q4_0 GEMM K step 64 at 512 / 2048 rows: qkv 512 0.795 -> 0.912, 2048 tie.
      - [x] (closed 03:05, rejected) decode weight prefetch into the SLC during attention / post-norms (prefetch_g4_gpu):
        L2 decode C=128 no effect at 4-8 MB, +4.9 ms at 32 MB. Code removed.
        Search online first (02:56): PRESERVE arXiv 2501.08192, arXiv 2504.06319, M2 Max SLC size / bandwidth.
      - [x] (closed 03:14, rejected) blocked hd 256 P V on the 64 x 128 / 256-thread kernel: 1024@1024 0.64 -> 0.75.
      - [x] (closed 03:17, no lever) 128-row Q4_0 GEMMs (tightest L1 cells: q 0.982, oq 0.967, qg 0.960, qkv 0.955):
        stream-K premise false. m=128 k=8192 scan: 168-178 tiles flat (8.3-8.7 us/tile), 336-352 and 496-512 linear
        (8.3-8.9 us/tile); the lone 180-tile jump (+23 %) = the probe re-reading one 23.6 MB weight set out of the SLC.
      - [x] 03:17 decode C=1024 / 4096 (66.6 / 73.9 ms vs C=128 49.6): kernel sums 53 / 54 ms -> post-prefill clock, same protocol
        for every framework; early_commit 64 rejected (+13 ms); post-norm prologue fold not built (230 MB L2 / GEMV). (03:38)
      - [x] (03:58, kept) Q4_0 decode GEMV subnormal nibble decode ("4x4s": masked nibbles read as f16 subnormals, no OR / 1024
        offset; 2.1 -> ~1.6 instructions per weight). L1 tie (cool, DRAM-bound); L2 decode C=1024 (hot) -2.9 % in both
        pairs, C=128 tie. Default; exponent decode removed.
      - [x] 03:58 the same subnormal decode in the prefill GEMM's Q4_0 tile loader (23 -> 13 ops per 8 weights,
        bit-identical). L1 gateup 128 -1.7 %, 512 rows -1.4 %, 2048 tie; L2 prefill 128 / 512 -1.6 / -2.0 %. Kept;
        prefill 128 recorded 892.49 ms (was 906.10). (04:22)
      - [x] 04:22 the same decode in the few-row kernel (prefill 16): L1 16 rows -3.7..-5.0 %, L2 prefill 16 -4.3 %; recorded
        126.73 ms (was 132.72). (04:46)
      - [x] 04:46 the tied LM head GEMV (lk_q40_gemv_ks_4x4_f32, mask decode) -> subnormal decode: L1 + L2 tie, reverted. (05:04)
      - [x] 05:04 decode GEMV "t": two fma chains on unscaled x (the compiler rematerialized x * 2^24 per row: fmul + fma
        per weight). L2 C=1024 / 4096 -3.7 / -3.5 %, C=128 -0.8 %; kept; recorded C=128 49.28, C=4096 71.34 ms. (05:24)
      - [x] 05:24 re-record cool L2 cases that may now beat the page (prefill 512 / 2048, decode C=1024 / 16384).
        C=16384 58.67 (was 67.21), prefill 2048 15629.46 recorded; 512 / C=1024 within 0.2 % of the page. (05:39)
      - [x] 05:39 LM head with the two-chain decode: L2 -0.7..-2.8 %, kept; recorded C=1024 64.20, C=4096 69.05 ms. (05:56)
      - [x] 05:56 decode GEMV shapes with the new decode (4x2s / 8x1s, fewer GPRs now) at L2 C=1024. Rejected: 65.60 / 70.16 / 83.67 ms. (06:06)
      - [x] 06:10 more rows per threadgroup: plain GEMV 4x8s (70 GPRs), 2x4s plain + GeGLU (llama.cpp mul_mv: 4 rows per
        simdgroup, 2 simdgroups). Plain 4x8s: L2 C=1024 -3.6 %, C=128 tie -> default; 2x4s rejected. (06:46)
      - [x] 06:46 cool decode re-measure (C=1024 / 4096 / 16384) for records. C=4096 68.56 recorded; C=16384 swings 58-79 ms with the
        post-fill clock (4x8s guard ok). (07:13)
      - [x] 07:13 next: research the post-prefill clock drop itself (energy per decode token, GPU power states). Profiled instead: walls 52 -> 103 ms
        within 10 calls (governor, not controllable); attention 4.9 ms = ~50 % of its KV bandwidth roofline. (07:16)
      - [x] 07:16 decode attention at C=1024 (sliding hd 256, 16 kv heads, G 2): not started; closed 08:51 (user: perf goals
        reached). Left as an idea in docs/models/gemma4.md (~11 us fixed cost per call vs the KV roofline, <= ~1 % / token).
      - [x] 07:20 global decode attention (hd 512, G 8; ~1 ms / token at C=4096, ~3.5 ms at 16384, 30 % of bandwidth):
        lk_g4_attn_dec_mma = the 8 heads as the 8 rows of a simdgroup matrix, S^T = K Q^T from cache-direct row-major
        K blocks, double-buffered partial S, key splits clamp(keys / 136, 15, 60) from 512 keys. L1 g4agq vs the
        vector kernel: 1024 -10 %, 4096 -20 %, 16384 -33 % (marginal cost now ~350 GB/s = DRAM roofline). L2 A B A B:
        C=4096 -1.3 %, C=16384 -3.8 %; recorded C=4096 66.23. Tests 101 + model opt 5/5. (08:35)
        Search online first: CUTLASS GQA decode (operand swap), MpFA (GQA group in MMA M), FlashInfer decode, llama.cpp
        flash_attn_ext_vec, MLX sdpa_vector (07:20 search: no head-folded MMA decode on Apple GPUs found).
      - [x] 08:35 decode attention fixed cost (~27 us per global call at L1): measured only, closed 08:51 (user: perf goals
        reached). Hot decode C=1024 profile: attention 5.5 ms of ~58 ms, gaps around it ~0.5 ms: folding the combine
        (last-split threadgroup, coherent(device) fence) would gain <= ~1 %; idea kept in docs/models/gemma4.md.
        Also measured 08:51: prefill GEMM at 128 rows = 86.6 % F32 (MMA) utilization vs 87.2 % for a plain f16 GEMM of the
        same shape (the dequant is ~free, prefill at the MMA roof); decode GeGLU GEMV ALU limiter 89 %, ~300
        instructions per 128 weights vs a ~208 floor (v32 + two-chain idea kept in docs/models/gemma4.md).
      - [x] (closed 23:44) L1 LOSER g4ag 1@128 (global decode attention, 128 keys): 1.012 vs MLX (ours 60.9 us, hot
        machine). Re-measured 0.83-0.96 over 5 recordings (ours 33-36 us); var1 / split changes rejected. L1 72 / 72.
        Search online first (23:36): MLX sdpa_vector / 2-pass decode (issue #3302: 2-pass for qL <= 8), mlx-native
        flash_attn_vec (main + reduce passes).
      - [x] (closed 09:10) next candidates (research 06:35): 48x48 Q4_0 tile (MFA's Apple7/8 choice; needs a new loader thread map),
        simdgroup async copy of raw Q4_0 blocks (MFA: helps Apple7/8), lower-energy decode GEMV variants.
        Search online first: MFA GEMMKernelDescriptor block sizes + async copy (GEMMHeaders.swift), applegpu ISA notes on
        async copy, llama.cpp mul_mv q4_0 instruction mix.
- [x] G4.14-15 beat every reference on every case (L1 then L2): recorded page lokinfer #1 on 8 / 8 (prefill 16 / 128 /
      512 / 2048 1.27 / 1.17 / 1.20 / 1.25x, decode C=128 / 1024 / 4096 / 16384 1.72 / 1.35 / 1.46 / 1.91x vs the best
      reference); the user declared the perf goals reached 2026-12-17 08:51.
- [x] G4.16 doc sweep (docs/models/gemma4.md, how-to-port-model-details.md, diaries): 04:45 docs/models/gemma4.md
      written; details doc steps 14-15 (instruction mix, decode clock, same-session A/B), benchmarking.md (pgrep
      self-match), plan status rows. Mac test suite 05:15: pytest 15831 passed (3946 skipped), Catch2 95 / 97 (2 skipped),
      EXIT 0; committed. Final pass 2026-12-17 09:23: docs/models/gemma4.md (subnormal decode, MMA decode attention, final
      table, measured ideas), guide-details + port-details tips, plan status, diary; full Mac test suite green.
