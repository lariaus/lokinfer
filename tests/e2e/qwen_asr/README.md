# Qwen3-ASR speech-to-text end-to-end test (english-practice's Python path -> lokinfer)

This folder validates lokinfer's speech-to-text against english-practice's own Qwen3-ASR transcription path:
- on 50 Kokoro-synthesized texts whose original text is known;
- on the user's own recordings.

Both lokinfer backends are tested: the Mac GPU (`SpeechToText`) and the iPhone GPU (the model graphs through LokiHost).
The procedure, the pass rule and the run history are in [docs/qwen-asr-e2e-test.md](../../../docs/qwen-asr-e2e-test.md).
Pytest does not collect anything here.

| file | what |
|---|---|
| `common.py` | paths, run dirs, WAV I/O, the text normalizer (Whisper's EnglishTextNormalizer) and the WER |
| `qwen_asr_model.py` | **verbatim copy** of english-practice `native-server/speech_to_text/lib/qwen_asr_model.py` (the reference) |
| `prepare.py` | step 1: samples the texts and synthesizes them with the Python Kokoro (using `../kokoro/`); decodes the recordings; writes the shared 16 kHz input |
| `run_backend.py` | step 2: transcribes every item with one backend (`python`, `python_b`, `mac_gpu`, `ios_gpu`) |
| `compare.py` | step 3: agreement / accuracy / sanity checks, PASS / FAIL, `summary.json` |
| `page.py` | step 4: the reading page `index.html` (TTS section, recordings section) |

Generated output goes to `e2e-runs/qwen_asr/<run>/`, which is git-ignored. That matters because the recordings are
private.
