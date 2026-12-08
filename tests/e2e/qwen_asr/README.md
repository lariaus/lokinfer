# Qwen3-ASR speech-to-text end-to-end test (Python reference -> lokinfer, Mac + iPhone, fully native)

This folder validates lokinfer's speech-to-text against the Python reference (transformers native Qwen3-ASR, the
model english-practice runs) on 50 Kokoro-synthesized texts, LibriSpeech clips of every scenario length, edge clips,
context / detected-language variants and, optionally, the user's recordings. Both devices run the whole lokinfer
pipeline: the Mac GPU (`SpeechToText`) and the iPhone GPU (an lk::text pipeline in LokiHost, audio sent as a blob).
The verdict is automatic. Procedure, rules and run history: [docs/qwen-asr-e2e-test.md](../../../docs/qwen-asr-e2e-test.md).
Pytest does not collect anything here (the checks are tested by tests/python/test_qwen_asr_e2e_compare.py).

| file | what |
|---|---|
| `run_all.py` | the whole test in one command: prepare, every backend under its lock, compare; exit 0 = PASS |
| `common.py` | paths, run dirs (`LOKINFER_E2E_RUNS` overrides), WAV I/O, the normalizer (Whisper's EnglishTextNormalizer), WER |
| `qwen_asr_model.py` | **verbatim copy** of english-practice `native-server/speech_to_text/lib/qwen_asr_model.py` (backend `python_app`) |
| `prepare.py` | step 1: TTS texts (Python Kokoro via `../kokoro/`), LibriSpeech clips, edge clips, request variants, recordings -> the shared 16 kHz input |
| `run_backend.py` | step 2: one backend (`python`, `python_b`, `python_app`, `mac_gpu`, `ios_gpu`) over every item |
| `compare.py` | step 3: agreement / accuracy / sanity / ids / language checks, PASS / FAIL, `summary.json`; `--inject FAULT` |
| `page.py` | optional: a page to browse a run (`index.html`) |

Generated output goes to `e2e-runs/qwen_asr/<run>/`, which is git-ignored. That matters because the recordings are
private.
