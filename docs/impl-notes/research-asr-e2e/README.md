# Research for the Qwen3-ASR E2E port (S0, 2026-12-08)

Four parallel online passes behind docs/impl-notes/qwen3-asr-e2e-plan.md (sources inside each file):

- [metrics.md](metrics.md): how ASR / audio-LLM E2E performance is benchmarked (inputs, TTFT / TPOT / RTFx, corpora, fairness).
- [frontend.md](frontend.md): a generic audio front end (schema, log-mel on Apple, resampling, decoding, VAD).
- [streaming.md](streaming.md): real-time ASR (Qwen3-ASR's own streaming algorithm, other systems, metrics, caching).
- [engines.md](engines.md): engines that run Qwen3-ASR on Mac / iPhone GPUs (the E2E competitors).

Each build step still starts with its own fresh research pass (user rule, 2026-12-08); these are the starting point only.

Per-step passes:

- [s3-pipeline.md](s3-pipeline.md) (S3): audio in a text pipeline (vLLM processors, llama.cpp mtmd, HF Qwen3-ASR).
- [s4-transcribe-cli.md](s4-transcribe-cli.md) (S4): transcription CLI conventions (whisper.cpp, OpenAI, mlx, qwen-asr).
- [s5-tests.md](s5-tests.md) (S5): ASR correctness testing.
- [s7-bench.md](s7-bench.md) (S7): per-adapter benchmark research and decisions.
