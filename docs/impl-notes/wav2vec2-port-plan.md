# wav2vec2-base-960h CTC port, Mac GPU (W2V)

User, 2026-12-20 11:12: native lokinfer inference for `facebook/wav2vec2-base-960h` (Wav2Vec2ForCTC), one mono 16 kHz
f32 waveform (PCM16 / 32768) -> frame-level CTC logits and contiguous f32 natural-log probabilities [frames, 32] in
the checkpoint's vocabulary order, for a later forced aligner (not built here). "All Metal, GPU model, no dependency, no
surprise": the whole forward pass is one lokinfer GPU graph, the processor's normalization included; the exported
package runs from C++ with no Python / PyTorch / ONNX. Model-level E2E tests only (waveform -> tensor). "Optimize the
hell out of this model": beat the fastest Mac GPU references on every case (how-to-port-model.txt steps 14-15).
Results go on the model results page (results.html).

## Status

| step | status |
|---|---|
| W2V.0 | done 11:28: todo + dashboard + this plan |
| W2V.1 | done 11:25: architecture below (read from modeling_wav2vec2.py / feature_extraction_wav2vec2.py, transformers 5.20.2) |
| W2V.2 | done 11:27: models/wav2vec2/reference.py (oracle, f64, f16w, torch f16 MPS, layer taps); frame formula checked |
| W2V.3 | done 11:45: ops below + research notes |
| W2V.4 | done 11:40: cases 1s / 5s / 10s / 20s / 30s (bench/perfdb.py) |
| W2V.5 | rule below (11:45); goldens = computed per test from the oracle (seconds on the CPU) |
| W2V.6 | refs (user: only the 1-2 best): MLX mlx-audio fp16 (30 s ~81 ms), torch MPS sdpa fp16 (~109 ms); Core AI / Core ML verified only |
| W2V.7 | done 11:52: basic graph, every activation f32 (precision findings below); 40 op tests |
| W2V.8 | done ~11:55: tests/models/test_wav2vec2.py (default 27 + slow 8 incl. 12 local real windows); worst logits max 0.19 |
| W2V.9 | done ~12:02: fusion plan below |
| W2V.10 | done 12:06: opt graph (fused kernels, own f32 MMA flash attention), op tests |
| W2V.11 | done 16:08: L1 45 / 45 won vs MLX, avg 0.811 (impl-notes/wav2vec2-mac-l1-scorecard.md); accepted by the user |
| W2V.12 | done 17:16: L2 5 / 5 won vs MLX fp16 (0.616 / 0.914 / 0.867 / 0.940 / 0.942, results.html); accepted by the user |
| W2V.13 | done 17:27: lokinfer-ctc/1 package + lk::speech::Wav2Vec2Ctc + lokinfer-wav2vec2 CLI (bit-identical to Python) |
| W2V.14 | dropped by the user ("ok ignore l3") |
| W2V.15 | dropped by the user ("finish the tasks, no more optis needed") |
| W2V.16 | doc sweep (docs/models/wav2vec2.md) + normal test suite |
| W2V.17 | done 18:05: alignment E2E test, PASS (docs/wav2vec2-align-e2e-test.md) |

## Model (W2V.1)

Checkpoint: revision 22aad52d435eb6dbaf354bdad9b0da84ce7d6156, f32 safetensors (94,396,320 parameters; the
training-only `masked_spec_embed` is absent and unused in eval). `do_stable_layer_norm` false = post-norm layers,
`feat_extract_norm` "group" = GroupNorm on the first conv only.

| block | computation (time-major [T, C] below) | numerics in the reference |
|---|---|---|
| processor | x' = (x - mean(x)) / sqrt(var(x) + 1e-7), per waveform, population variance | numpy f32 (pairwise sums) |
| conv0 | Conv1d 1 -> 512, k 10, s 5, no bias; GroupNorm(512 groups, 512 ch): per channel mean / var over time, eps 1e-5, affine; GELU (erf) | f32 |
| conv1-4 | Conv1d 512 -> 512, k 3, s 2, no bias; GELU | f32 |
| conv5-6 | Conv1d 512 -> 512, k 2, s 2, no bias; GELU | f32 |
| projection | LayerNorm(512, eps 1e-5) then Linear 512 -> 768 + bias | f32 |
| positional conv | Conv1d 768 -> 768, k 128, pad 64, groups 16 (48 ch each), bias, weight norm (dim 2: g[k] v[:, :, k] / ||v[:, :, k]||); drop the last output frame (SamePad, even k); GELU; h = LayerNorm(h + pos) | f32 |
| 12 x encoder layer | a = h + out(attn(q, k, v)), q/k/v/out Linear 768 + bias, 12 heads x 64, scale 1/8, full bidirectional softmax; h = LN(a); h = LN(h + fc2(gelu(fc1(h)))) fc1 768 -> 3072, fc2 3072 -> 768, eps 1e-5 | f32 eager |
| head | Linear 768 -> 32 + bias = logits; log_softmax over the 32 | f32 |

Frames: conv lengths L_{i+1} = floor((L_i - k_i) / s_i) + 1 compose to T = 1 + floor((N - 400) / 320) for N >= 400
(stride 320 = 20 ms, receptive field 400 = 25 ms); N < 400 has no frame and is rejected. 30 s (480,000 samples) ->
1499 frames, 1 s -> 49. Vocabulary (vocab.json): 0 `<pad>` (the CTC blank), 1 `<s>`, 2 `</s>`, 3 `<unk>`, 4 `|`
(word boundary), 5-31 `E T A O N I H S R D L U M W C F G Y P B V K ' X J Q Z`. Output order = these ids.

Measured magnitudes (2 s of seeded noise): conv0 |x| <= 12, conv6 <= 0.1, projection <= 6.6, positional <= 8.2,
encoder input <= 1.7, layer 11 <= 1.1: f16 range is no issue.

## Design

**One GPU graph per call, symbolic length.** Input `wave f32[N]` (N symbolic; T = (N - 400) // 320 + 1 is a lokinfer
dim expression, FloorDiv is supported). Outputs `logits f32[T, 32]`, `log_probs f32[T, 32]`. f16 weights and
activations, f32 accumulation, f32 statistics (normalization, GroupNorm, LayerNorm, softmax, log_softmax), f32 head
outputs. No batching (one waveform per call; batch items would be separate calls), no padding, no splitting: a 30 s
input is one attention context of 1499 frames.

**Entry points.**
- Python: `models/wav2vec2/model.py` `Wav2Vec2Ctc.load(variant="opt")` (fold from the HF snapshot) and
  `Wav2Vec2Ctc.from_package(dir)`; `__call__(samples) -> (logits, log_probs)` numpy f32, contiguous; ValueError for
  N < 400, non-1-D or non-finite input.
- C++: `include/lokinfer/speech/wav2vec2.h` `lk::speech::Wav2Vec2Ctc::load(dir)`, `run(const float*, size_t)` ->
  frames + logits + log-probs (f32, contiguous); the CLI `tools/lokinfer_wav2vec2.cpp` (`lokinfer-wav2vec2 MODEL_DIR
  AUDIO [--out out.npy] [--logits] [--bench K]`): reads WAV / m4a via lk::audio (downmix + resample to 16 kHz), or raw
  f32 samples, writes .npy, prints cold load, warm latency (median / p95), peak memory.
- Package: `models/wav2vec2/export.py` -> `~/.cache/lokinfer/models/wav2vec2-base-960h/` (manifest.json, graph
  skeleton, blobs/<sha256>), the Qwen3-ASR folder layout read with `readModelSplit`.

**Ops (W2V.3, basic first).** Reused: gemm_bias_f16_gpu, layernorm_f16_gpu, gelu_erf_f16_gpu, add_f16_gpu (basic);
gemm_bias_opt / layernorm_gemm_bias_opt / gemm_bias_gelu_opt / gemm_bias_add_opt (optimized). New:
- `w2v_normalize_f32_gpu` (wave f32[N] -> f32[N], the processor's statistics in f32);
- `conv1d_f16_gpu` (time-major x f16[L, Ci] (or f32 for conv0), w f16[k Ci, Co] k-major, stride, optional bias,
  groups) for the feature stack and the positional conv (basic: direct);
- `groupnorm_time_f16_gpu` (per-channel statistics over time, affine; the first conv's GroupNorm);
- `attention_full_f16_gpu` basic = attention_window_f16_gpu with window >= S (one window = full attention); the
  optimized one is a new full-attention flash kernel (query tiles x heads grid);
- `ctc_head_f32_gpu` (h @ w + b -> logits f32 and log_softmax f32, one dispatch).

**Optimized graph ideas (W2V.9, decided with the research):** conv1-6 as GEMMs whose A rows overlap (row t starts at
2t Ci, length k Ci: a strided-A GEMM, no im2col copy); conv0 a direct kernel (Ci = 1, k = 10) with the normalization
folded (conv(w, (x - m) / s) = (conv(w, x) - m sum(w)) / s) and the GroupNorm statistics; positional conv as 16
per-group implicit GEMMs (K = 128 x 48 = 6144: ~7 GFLOP at 1499 frames, as much as one encoder layer); post-norm
LayerNorms fused into the GEMM epilogues / prologues where the residual allows; flash attention with MMA tiles.

## Research (W2V.3, 2026-12-20 11:30-11:44)

Sources: wav2vec 2.0 (arXiv 2006.11477); transformers modeling_wav2vec2.py / feature_extraction_wav2vec2.py 5.20.2;
transformers #21534 (GroupNorm statistics include padded frames when batches are padded: we never pad);
mlx-audio `mlx_audio/stt/models/wav2vec/wav2vec.py` + `mms/mms.py` (a full MLX wav2vec2 with
`mx.fast.scaled_dot_product_attention`); MLX `conv_1D_gpu` (implicit-GEMM conv for C_per_group <= 4 or a multiple of
16) and `steel_attention` (bq 32, bk 32, f32 online softmax); PyTorch 2.16 MPS `sdpa_prefill_mps` (simdgroup-matrix
flash prefill); arXiv 2603.16922 Table 3 (M4 Pro 20-core GPU, PyTorch MPS, this model, batch 1: 10 s 47 / 45 ms f32 /
f16, 30 s 183 / 186 ms); Apple coreai-models `models/wav2vec2/export.py` (torchaudio WAV2VEC2_ASR_BASE_960H, 29
labels, dynamic length >= 720 samples); coremltools #1607 (GroupNorm conversion, fixed), FinDIT-Studio/alignkit-coreml
(a coremltools 9 conversion: ~98 % frame argmax agreement in fp16 on GPU / ANE, RangeDim slow); a ggml port
(engineerchuan/wav2vec2.cpp: positional conv as 16 per-group im2col + mul_mat, non-flash softmax): not competitive.

Work at 30 s (1499 frames): feature CNN ~73 GMAC (conv1 alone ~38: 48,000 rows x 1536 x 512), encoder GEMMs ~127
GMAC, attention ~41 GMAC, positional conv ~7 GMAC: ~250 GMAC = 0.5 TFLOP; at ~13.6 TFLOP/s f16 the compute floor is
~37 ms. conv0's output is 96,000 x 512 f16 = 98 MB (written once, read once by conv1).

Kernel consequences: in time-major [T, C], conv k / stride s over C channels is a GEMM whose A row t is the contiguous
slice x[s t C .. (s t + k) C) (lda = s C, K = k C, rows overlap): no im2col copy. k 2 / s 2 is a plain reshape
(K = 1024). conv0 (C 1, k 10, s 5) is memory-bound: compute it with the GroupNorm statistics (f32 sum / sum of squares
per channel) and apply normalize + GELU in conv1's A prologue. Positional conv: 16 groups of 48 channels, K = 6144 per
group: a batched GEMM over groups with N = 48. Attention: flash with MMA tiles, remainder tiles (1499 = 46 x 32 + 27).

## Correctness rule (W2V.5, decided 11:45 before any lokinfer output existed)

Calibration (11:35, models/wav2vec2/reference.py; truth = float64 on the true weights, which are exactly
f16-representable: f16 weights lose nothing):

| run | logits max abs vs f64 | RMS | rel L2 | frame argmax agreement |
|---|---|---|---|---|
| f32 CPU (the user's oracle), LibriSpeech s10 / s30 | 3.2e-3 / 2.8e-3 | 3.7e-4 / 2.9e-4 | 3.7e-5 / 3.1e-5 | 100 % |
| torch f32 MPS, s10 / s30 | 1.6e-3 / 4.1e-3 | 2.7e-4 / 2.3e-4 | 2.7e-5 / 2.5e-5 | 100 % |
| torch f16 MPS, s10 / s30 | 0.68 / 0.42 | 0.086 / 0.049 | 8.5e-3 / 5.2e-3 | 99.80 / 99.93 % |
| torch f16 MPS, seeded noise 5 s | 0.013 | 2.6e-3 | 4.6e-4 | 100 % |

torch's f16 errs by up to 0.68 logits on real speech: an f16 forward pass is only acceptable if it is clearly better
than that. lokinfer runs f16 weights (exact) and, after the precision findings below, f32 activations everywhere. Rule for the
model tests, every fixture, vs the float64 truth (and reported vs the user's f32 oracle too):
- shape exactly [T, 32], T = 1 + (N - 400) // 320; vocabulary order = vocab.json ids (checked by a permuted-head
  regression test); every value finite; per-frame logsumexp of the log-probs |lse| <= 1e-5;
- logits rel L2 <= 5e-3 and max abs <= 0.5 on real speech (<= 2e-3 / 0.05 on synthetic signals), cosine >= 0.99998;
- log-probs: max abs <= 0.5 over frames whose truth log-prob > -10 (the region an aligner uses);
- frame argmax agreement: every disagreement sits at a frame whose float64 top-2 gap < 0.5 logits; zero
  high-confidence disagreements (truth top-1 probability >= 0.9 and a different argmax);
- non-blank agreement (frames where either argmax is not `<pad>`): >= 99 %;
- after the optimized kernels, the same rule (no loosening).
These bounds sit at ~0.6-0.75x torch f16's worst measured error; if the f16 pass cannot meet them, the fix is f32 at the
measured weak point (layer-by-layer taps), not a looser bound.

### Precision findings (W2V.7, up to 11:44): every activation f32

1. First basic graph (f16 activations, f32 accumulation): s10 logits max 0.52, rel L2 5.0e-3. Layer taps: rel ~3e-4 to
   1e-3 up to layer 10, then 1.2e-2 at layer 11. Cause: layer 11's attention scores reach ~1.9e4 (|q| <= 188,
   |k| <= 31); k rounded to f16 alone moves the attention output by 2.8e-2 relative. Fix 1: q / k in f32. s10 then
   max 0.145, rel 8.1e-4.
2. s30 with f32 q / k: max 1.58 at ONE frame (885, a blank with a 17-logit margin), every other frame <= 0.34. The
   error grows on that row only, 0.009 (layer 3) -> 2.7 (layer 9), while each layer fed the exact input errs <= 1e-3
   there. Probes (float64 model, perturbing only row 885 of the encoder input): the frame is chaotic. Its gradient norm
   is 87 (every other row ~2), and the response is strongly non-linear: our f16 perturbation (max 1.1e-3) gives 1.41
   logits, half of it 0.15, a quarter 0.025, and 1 in 6 random 1e-3 perturbations gives > 1.3. torch f16's 0.145 at
   that frame was luck. Any f16 activation stream breaks the rule on this clip.
3. f32 encoder stream with an f16 conv stack: still 1.21 (the conv stack's f16 storage alone puts 2e-3 into the encoder
   input). Fix 2: every activation f32, weights f16 (exact). s30 logits max 7.6e-3, rel L2 3.0e-5, frame 885 0.003.
   Cost: f32 operands keep the same matrix-unit rate within ~10 % on Apple GPUs (published M1 Max simdgroup_matrix
   f32 ~3.2 vs f16 ~3.45 TFLOPS); extra traffic ~300 MB at 30 s (< 1 ms). The 98 MB conv0 output can go away entirely
   in the optimized graph (conv0 is 0.5 GMAC: recompute it in conv1's prologue after a stats-only pass).
   Remaining known rounding: the weight-normed positional conv weight is folded in float64, then rounded to f16 (the
   only weight that is not exactly representable): encoder-input error 5e-4, and the worst fixture (a local 30 s
   recording, logits max 0.19) traces to it. W2V.10: keep v (f16-exact) and apply the per-tap scale g[k] / ||v[:, :, k]||
   in f32 inside the positional conv: exact, no extra weight bytes.

## Fusion plan (W2V.9, ~12:00)

Work at 30 s (1499 frames): conv stack ~146 GFLOP (conv1 alone ~75), encoder GEMMs ~255, attention ~83, positional
conv ~14; ~500 GFLOP in all -> ~50 ms at the M2 Max's ~9-10 TF/s matrix rate. References (results.html): MLX 100 ms,
torch MPS 114 ms at 30 s; 6.1 / 10.8 ms at 1 s. Every activation f32 (precision findings); weights f32 in the first
optimized graph (lokinfer's f32 steel GEMM core takes f32 A and B; 378 MB of weights, held once), a mixed f16-weight
loader is a later per-shape option if the short cases turn out weight-bandwidth-bound.

Graph "opt" (one GPU graph, normalization included):
| step | kernel | notes |
|---|---|---|
| normalize | w2v_normalize (basic) | 2 MB, one threadgroup; split if L1 shows it |
| conv0 + GroupNorm stats | new: conv0 (k 10, s 5, Ci 1) writing f32 [L0, 512] + per-chunk (mean, M2) | 0.5 GMAC, stats merged per channel (Chan) |
| GN apply + GELU | new: elementwise in place | 197 MB r/w ~1 ms; later into conv1's A loader |
| conv1-6 | steel GEMM on the conv input with lda = stride x Ci, K = k x Ci (time-major rows of a window are contiguous: no im2col), weight [k x Ci, Co], erf-GELU epilogue | new host op over the existing tiles; erf-GELU epilogue added (act 3) |
| feature LN + projection | layernorm_f32 + steel GEMM + bias | |
| positional conv | new relayout to [16, T + 128, 48] (zero pads 64): each group = GEMM with lda = 48, K = 6144 (k, c), N = 48, bias + erf-GELU epilogue, written at column g x 48 | weight-norm folded in f32 (exact enough: f32 weights) |
| + residual + LN | add_bias_layernorm (zero bias) | |
| per layer | steel GEMM qkv (N 2304, no bias) -> flash attention f32 (adds the qkv bias) -> GEMM out + bias + residual -> LN -> GEMM fc1 + bias + erf-GELU -> GEMM fc2 + bias + residual -> LN | existing f32 attention: scalar, 32-query blocks; an MMA f32 flash attention is the expected next lever (83 GFLOP) |
| head | w2v_ctc_head (basic) | 1499 x 768 x 32: tiny |

Then (W2V.11, L1): every op at the 1 / 5 / 10 / 20 / 30 s shapes vs the same op in MLX (GPU time, dependent chains,
bench/external/ab_gpu_time.py), losers first; per-shape tile rules; candidates already visible: MMA flash attention
f32, conv1 (the biggest single GEMM: 47999 x 1536 x 512), conv0 fused with GN apply into conv1's loader.
