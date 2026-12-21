# MN5 (Mistral 5 Nano MXFP4): Level 2 forward-pass scorecard (Mac GPU, MN5.14)

Model: the NemoChonk-Nano-95B-A7B MXFP4 GGUF cut to its first 8 blocks + head (bench/models/mn5_truncate_gguf.py,
9.3 GB: blocks 0-1 GDP + dense FFN, 2 and 6 GDP, 3 and 7 DSA + MoE, 4-5 GDP + MoE; 4 MoE blocks x 512 MXFP4 experts).
Every expert of the kept blocks sits in GPU memory on both sides: ours Mn5(n_blocks=8) (resident mode, preload_experts()),
llama.cpp `-ngl 99 -fa 1` on the same file. No SSD streaming here: that is Level 3.

Shapes: the E2E prefill chunks (prefill T at position 0, T@P = a 1024-row chunk over P cached tokens; ours chunks the
prompt by 1024 rows, models/mn5/e2e_options.json) and decode at three contexts. Tools: bench/models/bench_mn5.py
(--engine ours | ref | check), balanced rounds with bench/l2/qwen38_fwd.py --model mn5 --ref llama.cpp (ours /
llama.cpp / llama.cpp / ours, LOKINFER_BENCH_WARM_S=6 on both: llama.cpp samples count after 6 s of back-to-back reps;
best ubatch of 512 / 1024 / 2048 per prefill cell). Thermal state recorded per row, no gates.

Correctness (bench_mn5.py --engine check): llama-server greedy on the 8-block file (300-token chat prompt, 48 tokens),
ours teacher-forced on the same ids: 47 / 48 argmax agree; the one miss is a near tie (our logit gap 0.001).
tests/models/test_mn5_resident.py: the resident graph = the streaming path (argmax equal, logit RMS < 0.02).

## Record 1 (2026-12-21 13:08-13:20, streaming path: 9 graphs per token)

| case | ours ms | llama.cpp ms | ours / llama.cpp |
|---|---|---|---|
| prefill 512 | 213.66 | 347.44 | 0.615 |
| prefill 1024 | 374.76 | 613.68 | 0.611 |
| prefill 1024@1024 | 373.48 | 633.11 | 0.590 |
| prefill 1024@3072 | 368.02 | 671.53 | 0.548 |
| decode C=128 | 8.31 | 9.52 | 0.873 |
| decode C=1024 | 9.85 | 9.59 | **1.028 (loser)** |
| decode C=4000 | 9.76 | 9.70 | **1.006 (loser)** |

Diagnosis (lokinfer.prof.overhead: command-buffer GPU span vs the call's host window): 9 command buffers per decode
token, 1.4 ms of 7.45 ms with the GPU idle: the host reads each MoE block's router ids (slot lookup) between graphs.
Fix: resident mode (models/mn5/model.py, model only): one [512, slot] pool per MoE block in the expert file's order
(slot = expert id), router ids index it on the GPU, the forward pass = one graph: 1 buffer, idle 0.6 ms (encoding 130
dispatches before the GPU starts), 6.9 ms. gpu.early_commit 2 / 16 / 32: no better (the GPU then waits on encoding).

## Record 2 (2026-12-21 13:30-13:41, resident, one graph per call): 7 / 7 won

| case | ours ms | llama.cpp ms | ours / llama.cpp | runs (ours; ref) |
|---|---|---|---|---|
| prefill 512 | 200.27 | 368.83 | 0.543 | 187.7, 212.9; 346.2, 391.5 |
| prefill 1024 | 363.39 | 646.02 | 0.563 | 342.4, 384.4; 608.9, 683.2 |
| prefill 1024@1024 | 363.55 | 678.82 | 0.536 | 343.4, 383.7; 672.7, 684.9 |
| prefill 1024@3072 | 367.63 | 711.98 | 0.516 | 352.0, 383.2; 719.3, 704.6 |
| decode C=128 | 8.07 | 10.28 | 0.785 | 7.8, 8.3; 9.2, 11.4 |
| decode C=1024 | 8.64 | 10.46 | 0.826 | 8.0, 9.3; 9.7, 11.2 |
| decode C=4000 | 8.84 | 11.14 | 0.794 | 8.0, 9.7; 11.1, 11.2 |

MLX: not a Level 2 reference: mlx-lm has no merged NemoChonk support (ml-explore/mlx-lm PR #2203 open, converted
checkpoints only), and the plan's reference is llama.cpp unless released mlx-lm runs the model (user, 2026-12-21: no
unmerged-branch setup).
