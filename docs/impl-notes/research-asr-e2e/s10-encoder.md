# S10 lead: encoder at 3-4 windows (research 2026-12-08 21:31, before any kernel change)

Gap (S7 Mac record 20-54-37): clip-30s encoder 79.5 vs 67.4 ms (mlx-qwen3-asr). Input: 3200 mel frames = 32 chunks of
100 frames = 416 tokens = 4 windows of 104. Sources read (ideas only, no code taken): mlx-qwen3-asr 0.4.4 encoder.py,
mlx-audio 0.6.4 qwen3_asr.py, transformers modeling_qwen3_asr.py, llama.cpp tools/mtmd/models/qwen3a.cpp + mtmd-audio.cpp,
MLX 0.32.5 conv.cpp / scaled_dot_product_attention.cpp, mlx-qwen3-asr docs/BENCHMARKS.md.

What the references run:
- mlx-qwen3-asr: the conv stem on all 32 chunks in one call, channels-last (32,128,100,1) -> (32,64,50,480) ->
  (32,32,25,480) -> (32,16,13,480), exact-erf GELU after each; MLX's implicit-GEMM conv for stride 2 (no im2col buffer,
  conv2 / conv3 bm = bn = 64), bias a separate add; then (416, 7680) x conv_out -> (416, 1024), f16 positional add.
  Layers: one sequence of 416 rows (M = 416 for every GEMM: q / k / v separate with fused bias, out, fc1 4096, fc2),
  fused SDPA with a dense (416 x 416) block mask below 20 windows (computes every tile: ~4x the needed attention work;
  its own benchmark: per-window segments 0.74x of dense at 8 windows, hence the 20-window threshold). No mx.compile.
- mlx-audio: same, chunks padded, a -1e9 dense mask always, q scaled by a separate multiply.
- transformers: batched NCHW conv per 100-frame chunk, padded positions dropped, varlen attention by cu_seqlens
  (window 104), GEMMs over all rows.
- llama.cpp mtmd: one encoder graph per 800-frame window (M = 104 GEMMs, 4 graphs in a row), conv = im2col + mul_mat.

Ranked suspects for our ~12 ms (measure first: our stem / conv_out / 24 layers split vs MLX's, with prof-lokinfer):
1. Conv stem: conv2 is a GEMM of M 25600 x K 4320 x N 480 (~106 GFLOP), conv3 M 6656 (~28 GFLOP): ~35 % of the
   encoder's ~390 GFLOP. A per-window stem, an explicit im2col (25600 x 4320 f16 = 220 MB) or f32 anywhere = the gap.
2. GEMM M: one M = 416 GEMM per projection (weights streamed once) vs per-window M = 104.
3. conv1 output traffic: (32,64,50,480) f16 = 98 MB written then re-read by bias + GELU; fuse bias + GELU into the conv.
4. Epilogues (bias / residual / GELU): activations 0.8-3.4 MB, <= 1-2 ms total.
5. Not the cause: attention (MLX does ~4x the work), QKV fusion (MLX has 3 separate GEMMs).
6. dtype: MLX casts the positional table to f16 so nothing promotes to f32; check our stem / positional path.

## Our side, read from the code (21:32)
- Our opt encoder (models/qwen3_asr/model.py _encoder_opt) already runs every layer GEMM at M = all rows (416 at 30 s)
  with fused qkv / bias / GELU / residual / clamp epilogues and a windowed attention: suspects 2, 4 and 5 are ruled out.
- The stem (audio_cnn_opt, docs/kernels/convolution.md): conv1 direct, conv2 / conv3 = im2col + own GEMM in batches of
  f16.cnn_batch = 8 chunks (Mac), conv_out one GEMM; im2col is 1.18 ms of the 30 s encoder.
- The big one: the diary's isolated encoder at 30 s is 47.5-49.4 ms warm (2026-12-07 ABBA), but the E2E record's
  encoder stage is 79.5 ms. The stage is wall time from features ready to rows ready (src/text/pipeline.cpp): the
  encoder run + its input upload + output handling. ~30 ms of it is not kernel time at warm clocks: suspects (a) the
  GPU clock ramp after the CPU front end (our mel runs on the CPU, the GPU idles during it; P5 saw 1.8x slower
  encoder + prefill depending on clock state), (b) per-new-shape planning / allocation in the executable, (c) the f32
  features copy. MLX's lazy graph keeps the GPU busy from its mel onward.
- First measurement after ALLDONE: prof-lokinfer GPU kernel time vs stage wall time for the clip-30s request inside the
  E2E worker (same idle pattern as the record), then the same with a GPU warm-up kick at request start as an A/B.

## Clock-ramp research (21:32, before measuring)
- Apple engineers (developer forums thread 702651, "Ensuring peak M1 GPU performance for short running kernels"):
  Apple GPUs ramp frequency slowly, short submissions never reach peak, and there is no API hint to ramp up; a user
  measured ~10 ms to reach the high state on an M1 Max. Thread 768160: the governor reacts to saturation, so work
  that alternates CPU and GPU phases is "unlikely to get clocked up"; keeping one GPU warp busy fixed it
  ("horrible, but extremely effective"). Apple's MPS tuning hints: up to 2.5 ms for an empty command buffer.
  Eclectic Light (2025-01): M4 Pro GPU at 1578 MHz under load, ~400 MHz for light work.
- Our request: CPU mel (front end) with the GPU idle, then the encoder, then prefill: the shape the forum describes.
  Candidate levers, only after the kernel-vs-wall measurement confirms the gap is clock: (1) the mel on the GPU
  (keeps the GPU busy from the start, MLX does this), (2) submit the encoder's upload + first layers while the CPU
  finishes the mel (overlap), (3) a low-cost GPU keep-busy kick at request start (opt-in knob; energy cost noted).
  Existing gpu.wait_spin_* knobs are CPU-side waits, not this.

## Record stage split re-read (21:33, session 21-13-16, lokinfer medians)
front_end / encoder / prefill ms: clip-30s 2.8 / 82.5 / 218.5; clip-5min 24.2 / 532.0 / 1637.6; clip-20min 104.3 /
2103.3 / 10895.3. Isolated encoder (diary 2026-12-07): 30 s ~48, 300 s 447, 1200 s ~2000-2250. So the E2E excess is
~+35 ms at 30 s (+70 %), ~+85 ms at 5 min (+19 %), ~0 at 20 min: a fixed-ish per-request cost (clock ramp from the
idle between requests, or per-request setup), not kernel efficiency. The CPU front end is only 2.8 ms at 30 s, so
"mel on the GPU" would not remove the idle (the GPU idles BETWEEN requests: the bench's cool-down / pacing); levers
(2) / (3) or a per-request setup fix are the candidates once measured.
