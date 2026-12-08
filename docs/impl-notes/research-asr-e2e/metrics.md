# E2E benchmarking of ASR / audio-LLM inference: how the field does it, and a scenario set for a lokinfer Qwen3-ASR-1.7B page

Research date: 2026-12-08. Wherever possible I read the harness source code, not just the docs. Bracketed numbers like [3] refer to the Sources list at the end.

---

## 1. How existing benchmarks define their inputs and metrics

| Harness / report | Input audio | Duration buckets / filters | Output length | Metrics reported | Encoder separate? |
|---|---|---|---|---|---|
| **vLLM `vllm bench serve`** (`ASRDataset`) [1][2][3] | HF datasets: LibriSpeech, VoxPopuli, TED-LIUM, AMI, GigaSpeech, SPGISpeech, Earnings22-Cleaned-AA (long-form), Earnings22-tiny | `--asr-min-audio-len-sec` / `--asr-max-audio-len-sec` filters (default 0 to inf), with avg/min/max/median duration logged. No fixed buckets. | `DEFAULT_OUTPUT_LEN = 1024`, sent as `max_completion_tokens`; natural EOS | TTFT, TPOT, ITL, E2EL (mean/median/std/P99 by default), req/s, tok/s, plus **`rtfx = sum(input_audio_duration) / benchmark_duration`** | No |
| **vLLM openai-audio request func** [2] | multipart WAV upload | n/a | as above | TTFT = `perf_counter` just before POST until the first SSE chunk with `choices`, so it **includes upload, audio decode, feature extraction, encoder, and prefill**. `language` is hard-coded to `"en"`; no temperature is sent. | No |
| **NVIDIA AIPerf ASR** [4][5] | LibriSpeech, VoxPopuli, GigaSpeech, AMI, SPGISpeech | **clips > 30 s skipped** | not limited | TTFT, time to 2nd token, ITL (excluding the first token), request latency, per-user tok/s; avg/min/max/p50/p90/p99/std. The docs note: "High TTFT variance is expected for ASR ... audio encoding time scales with clip duration". | No |
| **SGLang `benchmark/asr/bench_sglang.py`** [6] | default Earnings-22 tiny validation (511 clips); supports Whisper and **Qwen3-ASR-0.6B/1.7B** | filter < 30 s | temperature 0 | WER, avg/median/p95 request latency, req/s, output tok/s; one warm-up request | No |
| **MLPerf Inference v5.1 Whisper-large-v3** [7][8] | LibriSpeech dev-clean + dev-other ("dev-all"), **repackaged into samples close to but under 30 s**, 1633 samples | about 30 s each, **zero-padded to 30 s (mandatory)** | vLLM `SamplingParams(temperature=0, max_tokens=200)` | **tokens/s** (RTF explicitly rejected); WER must be at least 99% of the reference (97.93% word accuracy, bf16). Offline scenario; `use_token_latencies=1`. | No |
| **HF Open ASR Leaderboard** [9][10][11] | AMI, Earnings-22, GigaSpeech, LibriSpeech clean/other, SPGISpeech, TED-LIUM, VoxPopuli; multilingual track (FLEURS, MLS, CoVoST-2); **long-form track (>30 s): Earnings-21, Earnings-22, TED-LIUM, CORAAL** | short-form refs at most 30 s | Qwen: `max_new_tokens=512` ("matches qwen-asr default") | **RTFx = total audio s / total transcription s**, on an A100 (older runs) or H200 (current Qwen jobs), batch 64 when it fits. Timing starts **after audio is decoded to an array** and includes feature extraction plus generate. Warm-up via `--warmup_steps`. Qwen runs force `language="English"`. | No |
| **Qwen3-ASR tech report** [12][13] | ~**2 min** audio per sample | single length | eval: `max_new_tokens=1024`, greedy, bf16, vLLM 0.14 with CUDA graphs | RTF, throughput (= concurrency / RTF, seconds of audio per second), **TTFT avg and p95** (online). 1.7B: conc 1 RTF 0.0148, TTFT 102/113 ms; conc 128 TTFT 3392/6227 ms. 0.6B: TTFT 92 ms, 2000 s/s at conc 128. TTFT measurement point **not defined**. Concurrency 1 to 512. | No |
| **Riva / ASR NIM (Parakeet etc.)** [14][15] | one LibriSpeech dev-clean file (1272-135031-0000.wav); offline mode uses 5x concatenation | streaming chunks of 100/160/800 ms (also 320/960/1600) | greedy when no LM | Streaming: intermediate/final/overall latency, avg/p50/p90/p95/p99, with `--simulate_realtime`. Offline: **RTFX = audio duration / compute time**, at 1 and 32 streams. | No |
| **whisper.cpp `whisper-bench`** [16][17] | no real audio (`whisper_set_mel(ctx, nullptr, ...)`, so empty mel) | fixed 30 s window | synthetic: 256 single-token decodes, 5-token batched, 256-token prompt | `whisper_print_timings`: load, **mel, sample, encode, decode (per token), batchd, prompt**, all as separate per-run ms | **Yes (component bench)** |
| **faster-whisper README** [18] | one **13-minute** YouTube audio | single long file | beam 5 | wall time + VRAM/RAM, fp16/int8, batch 1 vs 8 | No |
| **Moonshine v1 / v2** [19][20] | v1: TED-LIUM clips of 10 to 55 s; speed comparison limited to clips up to 30 s. v2: "response latency". | v1 Fig. 1 sweeps 0 to 30 s; v2 notes TTFT grows with audio length (250 ms crossed at ~4.1 s on a 500 GOPS edge budget) | greedy with "**6 output tokens per second of audio**" cap | v2: **TTFT = "wall-clock time from audio arrival to first emitted text token"**; response latency = from VAD end-of-speech to returned text (Apple M3: Whisper-large-v3 11.3 s vs Moonshine 27 to 258 ms); compute load % (= 100 x RTF) | No |
| **WhisperKit paper / Argmax** [21][22] | TIMIT (latency); LibriSpeech test-clean, earnings22 10% subset, Common Voice 17 (accuracy) | streaming | n/a | Streaming latency = audio cursor minus transcript cursor, split into **hypothesis** (~0.46 s) and **confirmed** (~1.7 s) text; "speed factor" = audio s per wall s (M4 Mac mini); tokens/s on iPhone/Mac dashboards | Encoder latency table (M3 Max ANE) |
| **Artificial Analysis STT** [23] | AA-AgentTalk (8 to 109 s), VoxPopuli-Cleaned (5 to 38 s), Earnings22-Cleaned (6 files, **14 to 22 min**) | Speed factor measured on **10-min audio**; they warn it differs below 1 min | n/a | Batch: **Speed Factor = audio duration / API response time** (median of 4 runs). Streaming: **Time to First Partial** and **Time to Final Transcript**, both measured from VAD end-of-speech, 20 ms chunks. | No |
| **Voxtral** [24] | short (<30 s) vs long (>30 s: Earnings-21/22) WER split; up to 30 min per request (32k ctx) | <30 s / >30 s | n/a | accuracy only; Voxtral Realtime claims "sub-200 ms" configurable delay | No |

**Patterns:**
- Serving harnesses (vLLM, AIPerf, SGLang) do not bucket by duration. They draw from a natural distribution (mostly under 30 s, LibriSpeech-like, average about 7 s) and report percentiles.
- Long-form is always a **separate track**: Earnings-21/22, TED-LIUM, CORAAL, or concatenated LibriSpeech (MLPerf, Riva).
- Typical "single-number" lengths are about 30 s (MLPerf, Whisper window), **2 min** (Qwen3-ASR report), **10 min** (Artificial Analysis), and 13 min (faster-whisper).
- Nobody except whisper.cpp reports encoder time separately in the headline. Component breakdowns appear only in profiling tools.
- **Output length is never fixed.** It is natural EOS with a generous cap (200 for MLPerf at 30 s, 512 to 1024 for Qwen, 1024 for vLLM), or a cap tied to audio length (Moonshine: 6 tok/s).

## 2. Metric definitions

- **RTF** (classic real-time factor) = processing time / audio duration. Lower is better; < 1 means faster than real time. Moonshine v2's "compute load %" is RTF x 100.
- **RTFx** (inverse RTF) = audio duration / processing time. Higher is better. This is the Open ASR Leaderboard and vLLM definition [9][3]. Riva/NIM call it "RTFX = duration of audio transcribed / computation time" [14][15]. Argmax and Artificial Analysis call the same quantity "speed factor".
- **TTFT for audio input:**
  - vLLM measures it client-side from just before the HTTP request to the first streamed chunk. That **includes audio upload/decode, resampling, mel extraction, encoder, and LLM prefill** [2].
  - NVIDIA says TTFT "generally includes request queuing time, prefill time, and network latency" [25].
  - Moonshine v2: "from audio arrival to the first emitted text token" [20].
  - The Qwen report does not define it [12].
  - Consensus: TTFT = audio available (as samples) to first output token, so feature extraction and encoder are **in**. File decoding and resampling are in only for client-server harnesses.
- **Qwen3-ASR caveat:** in auto-LID mode the model first emits `language English<asr_text>` before the transcript [12][26]. "First token" is then a language tag, not text. With a forced language, the prompt already ends with `language X<asr_text>`, so the first generated token is transcript text [26].
- **TPOT** = (E2E latency − TTFT) / (output_tokens − 1). vLLM and AIPerf exclude the first token [3][25]. ITL is the per-gap distribution.
- **E2E latency / "time to final transcript"** = request start to last token, i.e. TTFT + (n−1) x TPOT. In streaming harnesses (Artificial Analysis, Moonshine v2, Riva), "time to final" is measured from **end of speech**, not from request start [23][20][14].
- **tokens/s**: per-user = output tokens / E2E; system = total output tokens / wall time [25]. MLPerf uses output tokens/s as its Whisper metric [7].
- **Which metric matters when:**
  - **Dictation / short utterances (1 to 10 s, batch 1):** the user waits from end of speech to text, so **TTFT plus E2E (time to final)** dominate. RTFx is misleading here: fixed overheads dominate, and Artificial Analysis warns speed factor varies below 1 min [23].
  - **Offline file transcription (minutes):** **RTFx / time-to-final** dominates. TTFT matters little, but the prefill and encoder of long audio do.
  - TPOT matters for both. ASR output is short (about 3 to 4 tok/s of speech), so for clips under about 30 s, TTFT (encoder + prefill) is often more than half of E2E.

## 3. Open-licensed corpora usable as fixed, reproducible inputs

| Corpus | License | Test size | Typical clip length | Long-form? |
|---|---|---|---|---|
| LibriSpeech test-clean / test-other [9] | CC-BY-4.0 | 5.4 h (2620 utts) / 5.1 h | mean ~7.4 s (5.4 h / 2620), up to ~35 s | Not natively. Chapters can be concatenated (MLPerf repackages to ~30 s; Riva concatenates 5x). |
| FLEURS [9] | CC-BY-4.0 | 2 to 3.5 h per language, 102 languages | ~10 s read sentences | No |
| Common Voice [27] | **CC0** | large | ≤10 s, now ≤15 s cap | No |
| VoxPopuli [9] | CC0 | 5 h (en) | 5 to 38 s (AA-cleaned) | No |
| AMI [9] | CC-BY-4.0 | 9 h | short segments; full meetings exist | Meetings (whole recordings) yes |
| TED-LIUM v3 [9] | **CC-BY-NC-ND-3.0** (non-commercial, no derivatives) | 3 h | segments; full talks ~10 to 20 min | Yes (long-form track) |
| Earnings-22 [9][28] | CC-BY-SA-4.0 | 119 h, 125 files (~57 min average); "chunked" config ≤20 s | full calls | **Yes**. AA-cleaned subset: 6 files, 14 to 22 min. |
| Earnings-21 [9] | CC-BY-SA-4.0 | 39 h | full calls | Yes |
| CORAAL [9] | CC-BY-NC-4.0 | 159 h | interviews | Yes |
| GigaSpeech / SPGISpeech | Apache-2.0 / user agreement (gated) | 40 h / 100 h | short | No |
| Synthetic TTS (e.g. Kokoro) | yours | any | any exact length | any. ContextASR-Bench uses synthetic audio and is criticized for it [29]. |

- **Best fit for a redistributable fixed input set:** LibriSpeech (CC-BY-4.0; attribution only). Use single utterances for short buckets and same-speaker chapter concatenation for 30 s / 2 min / 10 min.
- **Real spontaneous long-form:** Earnings-22 (CC-BY-SA). Share-alike only matters if you redistribute derived audio.
- **Avoid** TED-LIUM (ND/NC) and CORAAL (NC) for anything redistributed.

## 4. Text context / prompts

- **Qwen3-ASR:**
  - Context is a free-text string placed as the **system message**: `{"role":"system","content": context}` [26]. `transcribe(audio, context="", language=None)` accepts a per-item list.
  - Language forcing appends `language X<asr_text>` to the assistant prompt [26].
  - The report says biasing context was trained in SFT but reports **no biasing benchmark** [12].
  - The official eval used no language parameter [13]. The Open ASR Leaderboard forces `language="English"` [11].
- **Whisper:** `prompt` / `initial_prompt`. Only the **last 224 tokens** are used. It is treated as the previous transcript (style and spelling steering, not instructions) [30].
- **Harness practice:**
  - AIPerf sends a fixed "Transcribe this audio." [4].
  - Artificial Analysis sends "Transcribe the audio verbatim, outputting only spoken words in sequence." where accepted [23].
  - vLLM's Whisper path uses the bare control-token prompt [1].
  - **No major perf harness benchmarks context length as a performance dimension.** Context is only studied for accuracy: ContextASR-Bench (no / coarse / fine context, NE-WER) [29]; CTC-assisted contextual LLM-ASR (up to 2000 bias words) [31].
- **Perf impact:** context tokens add to prefill, so TTFT rises with context length. This is worth one scenario.

## 5. Fairness rules seen across engines

- **Same front-end in or out.**
  - Open ASR Leaderboard times from the decoded float array, including feature extraction [10].
  - vLLM, SGLang, and AIPerf time everything, including upload and decode [2][6].
  - MLPerf fixes padding: Whisper must be zero-padded to 30 s and may not be trimmed [8].
  - Rule: start the clock at 16 kHz mono float PCM in memory for every engine. Keep file decode and resample out (or report them separately).
- **Warm-up.** vLLM `--num-warmups` (default 0) [3]; Open ASR `--warmup_steps` (10 with torch.compile; 1 recording for long-form) [10]; SGLang 1 request [6]. Model load and compile are excluded everywhere.
- **Decoding.** Greedy / temperature 0 everywhere (MLPerf, Qwen eval, SGLang, Open ASR, Moonshine) [8][13][6][19]. Beam search appears only in legacy Whisper READMEs (faster-whisper beam 5 [18]).
- **max_new_tokens.** Natural EOS with a generous cap (200 MLPerf at 30 s; 512 Open ASR Qwen; 1024 Qwen eval and vLLM). Equal across engines. Verify output token counts match.
- **Language.**
  - Forced English in vLLM openai-audio [2], Open ASR (Qwen, Voxtral, etc.) [11][10], and Artificial Analysis for VoxPopuli [23].
  - Auto-detect in the Qwen report eval [13].
  - Forcing removes the LID-tag tokens, so it changes both the TTFT meaning and the token count.
- **Accuracy gate.** MLPerf requires ≥99% of reference accuracy [7]. Open ASR reports WER next to RTFx, with Whisper-normalizer text normalization [9][23].
- **Same precision.** MLPerf reference is bf16 [7]; Qwen eval is bf16 [13].

---

## Recommended scenario set for a lokinfer ASR E2E page (Mac GPU, iPhone GPU)

### Fixed inputs

Vendor the audio into the repo as 16 kHz mono WAV with a manifest (source IDs, sha256, durations, reference text). Use LibriSpeech test-clean (CC-BY-4.0, attribution in the manifest). Long buckets are consecutive utterances of one chapter and speaker, concatenated with no gaps added (the MLPerf / Riva repackaging approach). Optionally add one Earnings-22 excerpt for spontaneous long-form.

Audio-token counts below use Qwen3-ASR's encoder rate of 12.5 Hz (80 ms per token) [12]. Output tokens are estimated at about 3 to 4 per second of speech, plus a few template tokens.

| ID | Bucket | Audio | ≈ audio tokens (prefill) | ≈ output tokens | Primary metric | Use case |
|---|---|---|---|---|---|---|
| A1 | 2 s | single short utterance | ~25 | ~6 to 10 | **time to final**, TTFT | voice command |
| A2 | 5 s | single utterance | ~63 | ~15 to 20 | TTFT, time to final | dictation phrase |
| A3 | 10 s | single utterance | ~125 | ~30 to 40 | TTFT, TPOT, time to final | dictation sentence (≈ LibriSpeech / FLEURS mean) |
| A4 | 30 s | concatenated chapter | ~375 | ~100 | TTFT, TPOT, RTFx | Whisper-window parity (MLPerf, AIPerf, SGLang cap) |
| A5 | 2 min | concatenated chapter | ~1500 | ~400 | RTFx, TPOT, TTFT | matches Qwen3-ASR report's test length |
| A6 | 10 min | concatenated chapter (or Earnings-22 excerpt) | ~7500 | ~2000 | RTFx / time to final | file transcription; Artificial Analysis length |
| A7 (opt, Mac only) | 20 min | concatenated | ~15000 | ~4000 | RTFx | qwen-asr single-pass limit (`MAX_ASR_INPUT_SECONDS=1200`) [26]; probably skip on iPhone (memory) |

### Variants (on A3 only, to keep the grid small)

- **C1, context:** a ~100-token glossary system context (names/terms present in the clip). Measures prefill cost of context (TTFT delta).
- **C2, long context:** ~1000-token system context.
- **L1, auto-LID:** `language=None`. TTFT is reported both to the first token (language tag) and to the first transcript token.

### Fixed settings for every engine

- **Batch / concurrency:** batch 1, concurrency 1 (on-device single user).
- **Precision:** f16 weights (plain f16, per the existing lokinfer Llama scorecard rule); report the dtype per engine.
- **Decoding:** greedy (temperature 0), natural EOS, `max_new_tokens = max(64, ceil(6 x seconds))`, capped at 4096. The 6 tok/s heuristic is Moonshine's [19]. It is equal for all engines, and per-run output token counts are logged and must match the reference (or be flagged).
- **Language:** forced `English`, as in the Open ASR Leaderboard and vLLM [11][2]. Then the first generated token is transcript text.
- **Context:** empty system context (Qwen default), except C1/C2.
- **Input boundary:** the clock starts at 16 kHz mono float32 PCM in memory. It includes mel/fbank + encoder + prefill + decode + detokenize. It excludes WAV decode/resample and model load. Report "file → PCM" separately, once, for information.
- **Warm-up:** time-based warm-up, then many repeats per scenario (lokinfer rule: ≥30 runs or ≥2 s; median plus p90). iPhone: one cool-down per model, not per case.
- **Accuracy gate:** compute WER per scenario after Whisper-style normalization; a run only counts if WER ≤ reference WER + a small epsilon (MLPerf-style). Greedy transcripts should ideally be token-identical to the PyTorch bf16/f16 reference.

### Columns per cell (device x engine x scenario)

- **TTFT** (ms): PCM in to first transcript token. Sub-columns: front-end (fbank), encoder, LLM prefill.
- **TPOT** (ms) = (E2E − TTFT) / (n − 1); also decode tok/s = 1000 / TPOT.
- **E2E = time to final transcript** (ms).
- **RTFx** = audio s / E2E s. Also show RTF = 1 / RTFx if desired.
- Output token count n, WER, peak memory.

### What counts as #1 per device

- A1 to A3 are ranked on time to final.
- A4 to A7 are ranked on RTFx.
- TTFT and TPOT are shown as diagnostics and are separately ranked lines. This matches the "lead at kernel / forward / E2E levels" structure. Level-2 forward-pass shapes then follow directly from this table: encoder at 2/5/10/30/120/600 s audio, prefill at the matching token counts, and decode at KV positions ≈ prefill + n/2.

---

## Sources

1. vLLM `ASRDataset` source: https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/datasets/datasets.py
2. vLLM request functions (openai-audio TTFT, language="en"): https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/lib/endpoint_request_func.py
3. vLLM `serve.py` metrics (TPOT, ITL, E2EL, rtfx, warm-ups): https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py ; CLI docs: https://docs.vllm.ai/en/stable/benchmarking/cli/
4. NVIDIA AIPerf, Profile ASR Models with Public Datasets: https://docs.nvidia.com/aiperf/latest/tutorials/model-endpoint-guides/profile-asr-models-with-ai-perf
5. (same, v0.14) https://docs.nvidia.com/aiperf/v0.14.0/tutorials/model-endpoint-guides/profile-asr-models-with-ai-perf
6. SGLang ASR benchmark: https://github.com/sgl-project/sglang/tree/main/benchmark/asr
7. MLCommons, Whisper in MLPerf Inference v5.1: https://mlcommons.org/?p=3123
8. MLPerf reference speech2text (README, reference_SUT.py, mlperf.conf): https://github.com/mlcommons/inference/tree/master/speech2text
9. Open ASR Leaderboard paper: https://arxiv.org/html/2510.06961v4 ; blog: https://huggingface.co/blog/open-asr-leaderboard
10. Open ASR Leaderboard transformers eval script: https://github.com/huggingface/open_asr_leaderboard/blob/main/transformers/run_eval.py
11. Open ASR Leaderboard Qwen eval: https://github.com/huggingface/open_asr_leaderboard/tree/main/qwen
12. Qwen3-ASR Technical Report: https://arxiv.org/html/2601.21337
13. Qwen3-ASR README (eval settings): https://github.com/QwenLM/Qwen3-ASR
14. NVIDIA Riva ASR performance: https://docs.nvidia.com/deeplearning/riva/user-guide/docs/asr/asr-performance.html
15. NVIDIA ASR NIM performance: https://docs.nvidia.com/nim/speech/latest/reference/performances/asr/performance.html
16. whisper.cpp bench README: https://github.com/ggml-org/whisper.cpp/blob/master/examples/bench/README.md
17. whisper.cpp bench.cpp / whisper_print_timings: https://github.com/ggml-org/whisper.cpp/blob/master/examples/bench/bench.cpp , https://github.com/ggml-org/whisper.cpp/blob/master/src/whisper.cpp
18. faster-whisper benchmark: https://github.com/SYSTRAN/faster-whisper
19. Moonshine (v1) paper: https://arxiv.org/html/2410.15608v2
20. Moonshine v2 paper: https://arxiv.org/html/2602.12241v1 ; Flavors of Moonshine: https://arxiv.org/html/2509.02523v1
21. WhisperKit paper: https://arxiv.org/html/2507.10860v1
22. Argmax blog (speed factor): https://www.argmaxinc.com/blog/apple-and-argmax ; dashboard: https://huggingface.co/spaces/argmaxinc/whisperkit-benchmarks
23. Artificial Analysis STT methodology: https://artificialanalysis.ai/speech-to-text/methodology
24. Voxtral: https://mistral.ai/news/voxtral ; report https://arxiv.org/html/2507.13264v1
25. NVIDIA NIM LLM benchmarking metrics: https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html
26. qwen-asr package source (context as system msg, forced language, MAX_ASR_INPUT_SECONDS=1200, SAMPLE_RATE=16000, streaming chunk 2 s): https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_asr.py , https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/utils.py
27. Common Voice (CC0, 15 s clip cap): https://www.mozillafoundation.org/en/blog/clip-length-expansion-for-common-voice/ , https://en.wikipedia.org/wiki/Common_Voice
28. Earnings-22 paper: https://arxiv.org/abs/2203.15591 ; HF long-form: https://huggingface.co/datasets/distil-whisper/earnings22 , https://huggingface.co/datasets/hf-audio/asr-leaderboard-longform
29. ContextASR-Bench: https://arxiv.org/abs/2507.05727 ; IndicContextEval critique: https://arxiv.org/pdf/2606.19157
30. OpenAI Whisper prompting guide: https://developers.openai.com/cookbook/examples/whisper_prompting_guide
31. CTC-assisted LLM contextual ASR: https://arxiv.org/pdf/2411.06437
