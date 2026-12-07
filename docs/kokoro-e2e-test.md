# Kokoro TTS end-to-end test (Python reference vs lokinfer Mac GPU / iPhone GPU)

Step 2 of the full lokinfer test ([how-to-full-lokinfer-test.txt](how-to-full-lokinfer-test.txt)). **A correctness test,
not a performance test:** it checks that lokinfer's audio is *similar* to the Python reference (never identical: the
decoder draws random noise on every call). The scripts print timings, but they are informational only: never a pass
criterion, never recorded on the results page. **Long: run it only when the user asks** (or as part of a full test the
user started), never on my own initiative.

Code and the detailed reference: [`tests/e2e/kokoro/`](../tests/e2e/kokoro/README.md) (not collected by pytest).

## What it checks (the user's spec)

- The **full Kokoro pipeline exactly as english-practice runs it** (G2P, chunking, voice-pack row, per-chunk model call,
  concatenation into one WAV), on **225 texts** of every length: single words, phrases, sentences, 5-10 s sentences,
  20-40 s paragraphs, 40-110 s multi-chunk paragraphs, and edge cases (numbers, dates, abbreviations, emoji, URLs...),
  in 10 voices (~70 % the app's af_heart / am_echo pair).
- Three versions of every text:
  1. **Python reference**: english-practice's own model code (`kokoro_model.py`, a verbatim copy), PyTorch CPU;
  2. **lokinfer Mac GPU**: the same pipeline, the model call replaced by lokinfer's shipped Kokoro GPU model;
  3. **lokinfer iPhone GPU**: the same, the model call run on the phone through LokiHost's remote server (the rest of
     the pipeline stays on the Mac).
  A second Python run with other seeds (`python_b`) gives the noise floor: Kokoro's decoder draws random noise on every
  call, so even PyTorch against itself is never bit-identical.
- **Automatic compare** (`compare.py`):
  - durations: the sample count of every text and every chunk must equal Python's exactly;
  - similarity: english-practice's own `spectral_similarity` (cosine of log-magnitude spectrograms, from
    `native-server/tests/kokoro_port/fixtures/compare_packs.py`), lokinfer vs Python, judged against Python vs Python;
  - PASS = all audio present and finite, durations identical, median similarity >= the baseline median - 0.001, min >=
    the baseline min - 0.005. Outliers are listed for listening, not failed.
- **Manual compare** (`page.py`): a web page, one row per text: the text, then a play button for Python, Mac GPU and
  iPhone GPU audio, plus the similarities. The user listens and approves.

## How to run (~10 min of machine time + the listening)

The locks below only keep the run from overlapping other Mac / phone jobs; nothing here is a benchmark.

From `tests/e2e/kokoro/`, with the repo `.venv`; `RUN` = today's date; the phone deployed (`scripts/ios_deploy.sh`).

```sh
RUN=2026-11-14
../../../.venv/bin/python prepare.py --run $RUN                      # per-chunk inputs, as the app computes them
# Python references (~3 min each). Skip them when inputs.json / inputs.npz are byte-identical to an earlier run's
# (shasum): copy that run's audio/python, audio/python_b and results/python*.json instead (same inputs + seeds).
for b in python python_b; do ../../../scripts/lk-lock /tmp/lokinfer-macbench.lock ../../../.venv/bin/python run_backend.py $b --run $RUN; done
../../../scripts/lk-lock /tmp/lokinfer-macbench.lock ../../../.venv/bin/python run_backend.py mac_gpu --run $RUN   # ~25 s
for p in 1 2 3; do ../../../scripts/lk-lock /tmp/lokinfer-phone.lock sh -c "../../../.venv/bin/python run_backend.py ios_gpu --run $RUN --part $p/3"; done  # ~1 min
../../../.venv/bin/python compare.py --run $RUN                      # PASS / FAIL + summary.json
../../../.venv/bin/python page.py --run $RUN                         # e2e-runs/kokoro/$RUN/index.html
cd ../../../e2e-runs/kokoro/$RUN && ../../../.venv/bin/python -m http.server 8766 --bind 127.0.0.1   # then open it
```

Output (git-ignored): `e2e-runs/kokoro/<run>/`: inputs, `audio/<backend>/<id>.wav`, `results/`, `summary.json`,
`index.html`.

## Runs

| run | automatic | Mac GPU vs Python (median / min) | iPhone GPU vs Python | baseline Py vs Py | listening |
|---|---|---|---|---|---|
| 2026-11-03 | PASS | 0.99700 / 0.99001 | (see its summary.json) | 0.99710 / 0.99137 | approved by the user |
| 2026-11-14 | PASS (225 / 225, durations identical, 3 outliers each = short words / "A", within Py-vs-Py spread) | 0.99700 / 0.99001 | 0.99702 / 0.99048 | 0.99710 / 0.99137 | approved by the user (2026-11-14) |
| 2026-11-29 | PASS (225 / 225, durations identical, 3 outliers each = short words / "A", within Py-vs-Py spread; Python refs reused: inputs byte-identical to 2026-11-14) | 0.99700 / 0.99001 | 0.99702 / 0.99048 | 0.99710 / 0.99137 | approved by the user (2026-11-29) |
| 2026-12-07 | PASS (v0.0.3 on next: 225 / 225, durations identical, 3 outliers each = short words / "A", within Py-vs-Py spread; Python refs reused: inputs byte-identical to 2026-11-29) | 0.99700 / 0.99001 | 0.99702 / 0.99048 | 0.99710 / 0.99137 | automatic (no listening wait, docs/how-to-full-lokinfer-test.txt) |

2026-11-14 notes: the Python references were reused from 2026-11-03 (inputs byte-identical); Mac GPU vs iPhone GPU
median 0.99998.
