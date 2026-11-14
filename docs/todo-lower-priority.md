# lokinfer: lower-priority todo (one day, not now)

Work that is real but parked: the user's priority is the GPU (Mac + iPhone; user, 2026-11-14: "remember GPU is what
matters", "dont worry about mac CPU"). Items move here from docs/todo.md when deferred, and back when picked up.

**Rule for every item in this file (user, 2026-11-14):** write it so someone who wasn't there can pick it up cold:
- **Issue:** what is slower / wrong / missing, with the numbers (ours vs the baseline, device, case, date measured).
- **Why it was parked:** who decided, when, and why.
- **What needs to change:** the code paths / kernels / settings involved, and what is already ruled out.
- **How to measure:** the exact bench / profile / test commands and the protocol (cool-down, rounds).
- **Search online first:** the specific projects, kernels, issues or papers to read before writing code.
- **Done when:** the target that closes it.

---

## L1. Mac CPU decode 2 s / 10 s vs llama.cpp (was I4.61)

- **Issue:** on results.html, Qwen3-ASR Mac CPU decode 2 s and 10 s are the only Qwen rows where a measured baseline
  is ahead: lokinfer 29.86 / 30.46 ms vs llama.cpp CPU 29.82 / 30.25 ms (+0.1 / +0.7 %), rows as of 2026-11-14 (ours
  recorded 2026-11-07, llama.cpp's earlier). Every other CPU decode row is ours.
- **Why parked:** user, 2026-11-14: "dont worry about mac CPU" / GPU is what matters. The gap is noise-level.
- **What needs to change:** first nothing - re-measure. If a gap remains: the CPU decode GEMV path for f16 [K, N]
  weights (kernels/cpu, the decode GEMV streaming work of 2026-11-07, docs/models/qwen3-asr.md "CPU decode GEMV
  streaming (Mac)"); thread count / pool hand-off per step; llama.cpp's NEON / SME f16 GEMV structure.
- **How to measure:** both engines interleaved with the cool-down: `LOKINFER_BENCH_COOL_S=8
  bench/llama_compare/ab_llama.sh OUT 3 "decode 2s" "decode 10s"` adapted to `--device cpu` (the lokinfer side of
  ab_llama.sh is `bench_qwen3asr.py --device gpu`: switch it to cpu), Mac on AC, display asleep, nothing else running.
- **Search online first:** llama.cpp ggml-cpu f16 mul_mat / GEMV NEON and SME paths (source), KleidiAI f16 GEMV kernels,
  Apple's AMX / SME2 f16 matrix-vector throughput posts.
- **Done when:** both rows ours under the same protocol, or documented as a tie within noise.

## L2. iPhone CPU small convnets vs ExecuTorch XNNPACK (deferred by the user 2026-11-03)

- **Issue:** iPhone CPU, small models, lokinfer vs ExecuTorch XNNPACK (measured 2026-11-03): MobileNetV2 N=1 1.61 vs
  1.49 ms, N=8 8.58 vs 7.92 ms; DCGAN D N=1 0.18-0.28 vs 0.19 ms; ResNet-18 N=8 18.96 vs 18.67 ms. (MNIST was in the
  original list too.)
- **Why parked:** user, 2026-11-03 (deferred), and CPU is low priority (guide: "Put less effort on CPU"; 2026-11-14:
  GPU is what matters).
- **What needs to change / what is known:** the gap is spread over ~35 kernels of 50-100 us each, not one hot spot. It
  is NOT the GEMM math: single-threaded Accelerate (AMX) runs MobileNetV2's pointwise shapes (K = 16-144) at
  500-1000 GFLOP/s (M2 Max microbench, 2026-11-01), so a NEON micro-kernel would be slower. Suspects: per-kernel fixed
  costs (thread-pool hand-off, separate im2col / epilogue passes), memory traffic between unfused depthwise / pointwise
  layers. Profile per-kernel time vs FLOPs on the phone before changing anything; then candidates are fusing dw + pw
  (+ bias / ReLU6) into one pass, fewer pool hand-offs per layer (whole-layer tasks), and XNNPACK-style packed weights.
- **How to measure:** `prof-lokinfer run mobilenet_v2 -d iphone-cpu` (and resnet18 / dcgan_d) for the per-kernel table;
  the dashboard benches for the rows (docs/benchmarking.md; iPhone cooled per case).
- **Search online first:** XNNPACK's conv / depthwise micro-kernels (source + design docs), the ExecuTorch XNNPACK
  delegate's partitioning, KleidiAI SME2 conv / igemm kernels, Arm's posts on SME2 convs, ncnn / MNN ARM conv tricks
  (winograd F(6,3), packing), issues on small-batch conv latency.
- **Done when:** each listed row ours (or within the dashboard's 5-10 % band for these breadth models, docs/todo.md goals).
