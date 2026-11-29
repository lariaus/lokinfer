# Llama 3.2 1B Instruct, f16, iPhone GPU: E2E pipeline

Current state (2026-11-29): forward pass ported and tuned (decode 19.9-22.7 ms, ~96 % of the 19.1 ms floor for
2.14 GB read per token at ~112 GB/s; prefill 2048 in 425 ms). The E2E pipeline will run wholly on the phone (LokiHost
LOAD_PIPELINE / GENERATE); not built yet (todo L4).

Known levers to try (2026-11-29 research pass): pipelined loop (expected 2-5 % here: per-commit idle is larger on the
phone), commit granularity under pipelining, block-not-spin waits (thermals), hd64 fused RoPE + KV-write decode
attention, prefill attention at long prompts (~37 % of an 8k prefill), check background state before each launch.
