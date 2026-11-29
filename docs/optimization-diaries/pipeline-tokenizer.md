# Pipeline component: tokenizer

Current state (2026-11-29): byte-level BPE in `src/text/tokenizer*` (Qwen2 + Llama 3 split schemes, NFC or none,
ignore_merges), O(n log n) heap merge, added-token first-byte prefilter; no piece cache, no ASCII fast lane yet. Llama 3:
identical to HF `tokenizers` on every test (0 mismatches over 56k fuzz encodes). Speed vs HF / tiktoken / llama.cpp not
benchmarked yet (L7 component bench).

## 2026-11-29 · Llama 3 support + heap merge (O(n^2) rescan -> O(n log n)) · kept
- Idea: the existing merge loop rescanned every pair and erased one element per merge (O(n^2)); HF and llama.cpp use a
  priority queue over a linked symbol list. Needed for Llama 3 (long single pre-tokens such as letter runs) and for
  catastrophic inputs.
- Method: `.venv/bin/python` driving the bound C++ tokenizer vs HF `tokenizers` 0.23.3 (`Tokenizer.from_file`),
  M2 Max, one run each (correctness-first; no warm-up protocol: a first number, not a benchmark).
- Result: identical ids on everything; `"a" * 100000` 36.9 ms, `"\n" * 50000` 20.0 ms, `" " * 50000` 20.7 ms,
  `"1" * 30000` 7.1 ms, `"ab" * 40000` 25.9 ms; the 28,000-string fuzz x 2 special modes in 1.6 s including the HF calls.
  Load of the 4.84 MB Llama 3 file: 15.8 ms (HF JSON load: 193 ms).
- Decision: kept. Retry nothing; next tokenizer step is the L7 component benchmark (vs HF, tiktoken, llama.cpp) and a
  piece memo only if prompts of chat size show tokenization in the TTFT profile.
- Refs: todo L2, docs/how-to-port-transformer-model-details.md "The Tokenizer" (update 2026-11-29),
  src/text/tokenizer_encode.cpp.
