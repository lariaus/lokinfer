# Qwen-ASR speech-to-text end-to-end test (Python reference vs lokinfer Mac GPU / iPhone GPU)

Part of the full lokinfer test ([how-to-full-lokinfer-test.txt](how-to-full-lokinfer-test.txt)). **This is a
correctness test, not a performance test.** It checks that lokinfer's transcripts match the Python reference
(transformers' native Qwen3-ASR, the model english-practice runs) and that lokinfer recognizes speech as well as the
reference does. Timings are printed for information only: never a pass criterion, never recorded on the results page.
**Run it only when the user asks**, or as part of a full test the user started (~10 min of machine time).

**Fully native and automatic since S5 (2026-12-08):** both devices run the whole lokinfer pipeline (audio in, text
out: front end, encoder, prefill, decode, post-processing), and the verdict is computed (no page to read, no
listening). The hybrid of 2026-11-15 .. 12-07 (iPhone graphs driven by a Mac loop with Mac features and detokenizer)
is retired. Code: [`tests/e2e/qwen_asr/`](../tests/e2e/qwen_asr/README.md) (pytest does not collect it); the checks
themselves are tested by `tests/python/test_qwen_asr_e2e_compare.py`. Research behind the rules:
[impl-notes/research-asr-e2e/s5-tests.md](impl-notes/research-asr-e2e/s5-tests.md).

## Inputs (75 requests by default)

Every backend gets the same 16 kHz mono float32 PCM (converted once by lokinfer's front end).
1. **Text -> TTS -> STT, 50 texts** sampled from the Kokoro e2e corpus with fixed quotas and seed (4 words, 4 phrases,
   15 sentences, 9 long sentences, 5 paragraphs, 4 long multi-chunk paragraphs, 9 edge cases: numbers, currencies,
   dates, abbreviations), the 10 Kokoro voices in turn, synthesized with the Python Kokoro as english-practice does it
   (~525 s). The original text is known.
2. **LibriSpeech test-clean clips of every scenario length**: 2 s, 5 s, 10 s, 30 s, 60 s, 111 s, 5 min
   (`--long`: + 20 min, Mac only: beyond the iPhone's one-pass capacity). Text: LibriSpeech's transcript.
3. **Edge clips**: 0.3 s (padded to 0.5 s), exactly 1 s, exactly one encoder window (8 s) and one + 1 frame, silence,
   noise, a 440 Hz tone.
4. **Request variants** on the same audio: context (the S1 golden glossary and ~1000-token prose on s10; the prose as an
   unrelated context on 3 TTS sentences) and the detected language (`auto`) on s2, s10 and 4 TTS sentences.
5. Optional: **the user's recordings** (`--recordings DIR`, checked against DIR/SHA256SUMS, decoded by ffmpeg; private:
   they stay in the git-ignored run directory).

## Backends

- `python`: the reference, transformers native Qwen3-ASR on MPS, f16, greedy, max_new_tokens 128 + 8 s, through
  `models/qwen3_asr/pipeline_reference.py` (the processor's request with the item's context / language): text,
  language, generated ids and the top-1 - top-2 logit margin at every step.
- `python_b`: the same in bf16 (the checkpoint's precision): how far a legitimate numeric difference moves the text.
- `python_app` (optional, informational): english-practice's own code (`qwen_asr_model.py`), default requests only.
- `mac_gpu`: `SpeechToText` (C++) on the shipped model folder, Mac GPU.
- `ios_gpu`: the model folder loaded as an lk::text pipeline in LokiHost; each request is a GENERATE with the PCM as a
  blob: the whole pipeline runs on the phone.

## Verdict (`compare.py`)

Transcripts are normalized with Whisper's EnglishTextNormalizer; WER is corpus level (total errors / total reference
words). For each lokinfer backend, Mac AND iPhone (a run missing one FAILS):
1. **Agreement**: corpus WER vs the reference <= python_b's + 0.01, exact-match rate >= python_b's - 10 points.
2. **Accuracy** (TTS + clips): corpus WER vs the original text <= the reference's + 0.01.
3. **Sanity**: no errors, no missing items, no empty text where the reference has one.
4. **Ids**: the generated ids equal the reference's, or the first difference is at a reference near-tie (top-2 gap
   < 0.05, the golden tests' rule); one divergence elsewhere fails.
5. **Language**: detected-language requests detect the reference's language.

Items with WER > 10 % vs the reference are listed as outliers. **Break it on purpose**: `compare.py --inject
word|ids|empty|missing|language|accuracy` corrupts the lokinfer results in memory and must print FAIL (a fault run
never overwrites the verdict files); the unit test runs every fault plus a missing device on a synthetic run.

## How to run (~10 min of machine time)

The phone deployed (`scripts/ios_deploy.sh`, LokiHost in the foreground, USB), the model folder exported
(`python -m models.qwen3_asr.export`). From the repo root:

```sh
.venv/bin/python tests/e2e/qwen_asr/run_all.py --run 2026-12-08        # prepare, 4 backends, verdict; exit 0 = PASS
.venv/bin/python tests/e2e/qwen_asr/run_all.py --run 2026-12-08 --recordings DIR --long   # + recordings, + 20 min
.venv/bin/python tests/e2e/qwen_asr/page.py --run 2026-12-08           # optional: a page to browse the run
```

`run_all.py` resumes (done items are skipped; `--redo` reruns). The steps alone: `prepare.py`, `run_backend.py
BACKEND`, `compare.py`. Output (git-ignored) in `e2e-runs/qwen_asr/<run>/`: `items.json`, `audio_tts/`, `audio16/`,
`results/<backend>.json`, `rows.json`, `summary.json`.

## Runs

| run | automatic | lokinfer Mac GPU vs Python | lokinfer iPhone GPU vs Python | Python bf16 vs Python (baseline) | WER vs original (Python / Mac / iPhone) | reading |
|---|---|---|---|---|---|---|
| 2026-11-15 | PASS (55 items: 50 TTS + 5 recordings; Mac + iPhone re-run 11:57 with the certified LM head (P11): still 55 / 55 identical) | WER 0, identical 55 / 55 | WER 0, identical 55 / 55 | WER 0.04 %, identical 53 / 55 (2 recordings) | 0.57 % / 0.57 % / 0.57 % | approved by the user (2026-11-15) |
| 2026-11-29 | PASS (55 items: 50 TTS + 5 recordings) | WER 0, identical 55 / 55 | WER 0, identical 55 / 55 | WER 0.04 %, identical 53 / 55 | 0.57 % / 0.57 % / 0.57 % | approved by the user (2026-11-29) |
| 2026-12-07 | PASS (v0.0.3 on next; 55 items: 50 TTS + 5 recordings) | WER 0, identical 55 / 55 | WER 0, identical 55 / 55 | WER 0.04 %, identical 53 / 55 | 0.57 % / 0.57 % / 0.57 % | automatic (no listening wait) |
| 2026-12-07 (rerun) | PASS (iPhone backend now with the shipped iphone-gpu runtime options, incl. the T3 few-row defaults; before it ran the built-in defaults) | WER 0, identical 55 / 55 | WER 0, identical 55 / 55 | WER 0.04 %, identical 53 / 55 | 0.57 % / 0.57 % / 0.57 % | automatic |
| 2026-12-08-s5 | PASS (native + automatic, S5: 75 requests = 50 TTS, 7 LibriSpeech 2 s - 5 min, 7 edge, 11 context / auto-lang variants; ids gate: Mac 74 equal + 1 near-tie flip, iPhone 75 / 75 equal, language 6 / 6; every gate broken on purpose with --inject: FAIL each; english-practice's code == reference 64 / 64) | WER 0, identical 74 / 75 | WER 0, identical 75 / 75 (whole pipeline on the phone) | WER 0, identical 73 / 75 | 6.45 % / 6.45 % / 6.45 % (TTS + clips; the clips' last LibriSpeech utterance is cut by the pause cut) | automatic |
