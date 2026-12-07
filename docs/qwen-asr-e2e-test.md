# Qwen-ASR speech-to-text end-to-end test (Python reference vs lokinfer Mac GPU / iPhone GPU)

Part of the full lokinfer test ([how-to-full-lokinfer-test.txt](how-to-full-lokinfer-test.txt)). **This is a
correctness test, not a performance test.** It checks that lokinfer's transcripts match the Python reference that
english-practice runs today, and that lokinfer recognizes speech as well as that reference does. The scripts print
timings for information only: they are never a pass criterion and are never recorded on the results page. **Run it
only when the user asks**, or as part of a full test the user started (~10 min of machine time, plus the reading).

The code and its detailed reference are in [`tests/e2e/qwen_asr/`](../tests/e2e/qwen_asr/README.md). Pytest does not
collect them.

## What it checks (the user's spec)

**Two kinds of audio.** Each one goes through the same 16 kHz mono float32 PCM for every backend, converted once by
lokinfer's front end.
1. **Text -> TTS -> STT**, 50 texts. They are sampled from the Kokoro e2e corpus (tests/e2e/kokoro/texts.json) with
   fixed per-class quotas and a fixed seed:
   - 4 words, 4 phrases, 15 sentences;
   - 9 long sentences, 5 paragraphs, 4 long multi-chunk paragraphs;
   - 9 edge cases (numbers, currencies, dates, abbreviations...).

   Voices cycle over all 10 Kokoro voices. The texts are synthesized with the **Python Kokoro exactly as
   english-practice does it** (the Kokoro harness's code, the app's `kokoro_model.py`), as ~525 s of audio. The
   original text is known.
2. **The user's own recordings**, the `--recordings DIR` option: real speech, 3-110 s.
   - The files are checked against DIR/SHA256SUMS.
   - They are decoded with ffmpeg (the app records Opus in m4a).
   - They are private: they stay in the git-ignored run directory and are never committed or named in the repo.

**Four transcripts per item:**
1. **Python reference:** english-practice's own Qwen3-ASR code (`qwen_asr_model.py`, a verbatim copy of the app's
   `native-server/speech_to_text/lib/qwen_asr_model.py`). It runs transformers on MPS in f16, greedy,
   max_new_tokens 128 + 8 s, transcription_only.
2. **Python bf16 baseline:** the same code with the model in bf16, the checkpoint's own precision. This is an equally
   valid implementation that differs from the reference by numeric noise only. It measures how far a correct
   implementation can legitimately land, i.e. the yardstick of "close enough".
3. **lokinfer Mac GPU:** `SpeechToText` (the C++ API: front end, encoder, prefill, decode, tokenizer, text parsing)
   on the exported model folder.
4. **lokinfer iPhone GPU:** the same model graphs run on the phone through LokiHost's remote executor, with the KV
   cache on the phone. The greedy loop, the log-mel and the detokenizer (lokinfer's) run on the Mac. SpeechToText
   itself has no iPhone binding yet.

**Automatic compare** (`compare.py`). Transcripts are normalized with Whisper's EnglishTextNormalizer, the Open ASR
Leaderboard's: case, punctuation, number and currency formats. They are then compared by word error rate (corpus
WER = total errors / total reference words), and the raw strings are also checked for exact equality.
- **Agreement**, for every lokinfer backend vs the Python reference: corpus WER <= the bf16 baseline's WER + 0.01,
  and an exact-match rate >= the baseline's - 10 points.
- **Accuracy**, on the TTS items vs the original text: lokinfer's corpus WER <= the Python reference's + 0.01.
- **Sanity:** no errors, no missing items, and no empty text where Python has one.
- **PASS** = all three, for **both devices**: lokinfer Mac GPU and lokinfer iPhone GPU. A run missing either device FAILS.
- Items with WER > 10 % vs Python are listed as outliers for reading, not failed one by one: greedy decoding may
  legitimately flip at a near-tie, as in the golden tests' rule.

**Manual compare** (`page.py`): a web page with two sections. Section 1 has one row per text: the original text, a
play button, then the four transcripts, with the words that differ from Python highlighted and their WER. Section 2
has the same for the recordings, without an original text. The user reads it and approves.

## How to run (~10 min of machine time + the reading)

Run from `tests/e2e/qwen_asr/` with the repo `.venv`. Set `RUN` to today's date. The phone must be deployed
(`scripts/ios_deploy.sh`, LokiHost in the foreground). The model folder must exist
(`python -m models.qwen3_asr.export`). The locks only keep the run from overlapping other jobs.

```sh
RUN=2026-11-15
../../../.venv/bin/python prepare.py --run $RUN --recordings DIR       # TTS (~1 min) + the recordings
for b in python python_b mac_gpu; do                                     # ~1 min each
  ../../../scripts/lk-lock /tmp/lokinfer-bigmodel.lock ../../../.venv/bin/python run_backend.py $b --run $RUN
done
../../../scripts/lk-lock /tmp/lokinfer-phone.lock ../../../.venv/bin/python run_backend.py ios_gpu --run $RUN  # ~3.5 min
../../../.venv/bin/python compare.py --run $RUN                          # PASS / FAIL + summary.json
../../../.venv/bin/python page.py --run $RUN                             # e2e-runs/qwen_asr/$RUN/index.html
cd ../../../e2e-runs/qwen_asr/$RUN && ../../../.venv/bin/python -m http.server 8768 --bind 127.0.0.1   # then open it
```

Output (git-ignored) goes to `e2e-runs/qwen_asr/<run>/`:
- `items.json`;
- `audio_tts/` (the 24 kHz Kokoro WAVs);
- `audio16/` (the shared model input);
- `audio_play/`;
- `results/<backend>.json`;
- `rows.json`, `summary.json`, `index.html`.

## Runs

| run | automatic | lokinfer Mac GPU vs Python | lokinfer iPhone GPU vs Python | Python bf16 vs Python (baseline) | WER vs original (Python / Mac / iPhone) | reading |
|---|---|---|---|---|---|---|
| 2026-11-15 | PASS (55 items: 50 TTS + 5 recordings; Mac + iPhone re-run 11:57 with the certified LM head (P11): still 55 / 55 identical) | WER 0, identical 55 / 55 | WER 0, identical 55 / 55 | WER 0.04 %, identical 53 / 55 (2 recordings) | 0.57 % / 0.57 % / 0.57 % | approved by the user (2026-11-15) |
| 2026-11-29 | PASS (55 items: 50 TTS + 5 recordings) | WER 0, identical 55 / 55 | WER 0, identical 55 / 55 | WER 0.04 %, identical 53 / 55 | 0.57 % / 0.57 % / 0.57 % | approved by the user (2026-11-29) |
| 2026-12-07 | PASS (v0.0.3 on next; 55 items: 50 TTS + 5 recordings) | WER 0, identical 55 / 55 | WER 0, identical 55 / 55 | WER 0.04 %, identical 53 / 55 | 0.57 % / 0.57 % / 0.57 % | automatic (no listening wait) |
| 2026-12-07 (rerun) | PASS (iPhone backend now with the shipped iphone-gpu runtime options, incl. the T3 few-row defaults; before it ran the built-in defaults) | WER 0, identical 55 / 55 | WER 0, identical 55 / 55 | WER 0.04 %, identical 53 / 55 | 0.57 % / 0.57 % / 0.57 % | automatic |
