# wav2vec2 alignment end-to-end test (Python reference vs lokinfer Mac GPU)

Machine-only correctness check of word alignments computed from lokinfer's wav2vec2 (the `lokinfer-wav2vec2` CLI on the
exported package) against the PyTorch reference, with the app's CTC forced aligner, on LibriSpeech test-clean (+ MFA
word timings), Kokoro-generated speech (+ Kokoro's word timings) and edge clips. Rules, inputs and runs:
[docs/wav2vec2-align-e2e-test.md](../../../docs/wav2vec2-align-e2e-test.md). Not part of pytest (nothing here is
collected); its helpers are tested by `tests/python/test_wav2vec2_align_e2e.py`.

| file | what |
|---|---|
| `common.py` | paths, run dirs, PCM16 WAV I/O, the app's pass -> <= 30 s call split and CTC forced aligner |
| `prepare.py` | step 1: items (audio16/<id>.wav, text, reference word timings) -> `items.json` |
| `run_backend.py` | step 2: one backend's emissions (`python` MPS f32, `python_b` MPS fp16, `mac_gpu` lokinfer) + alignments |
| `compare.py` | step 3: the automatic verdict -> `summary.json`, PASS / FAIL |

Output goes to `e2e-runs/wav2vec2_align/<run>/` (git-ignored).
