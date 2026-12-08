"""S5 break-it-on-purpose: the automatic verdict of the Qwen3-ASR E2E test (tests/e2e/qwen_asr/compare.py) PASSES on
clean results and FAILS on every injected fault (--inject word | ids | empty | missing | language | accuracy), and when
a device is missing. A synthetic run (no model, ~1 s): the checks themselves are what is tested."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "tests" / "e2e" / "qwen_asr"
FAULTS = ("word", "ids", "empty", "missing", "language", "accuracy")
WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike".split()


def _run(tmp, *args):
    env = {**os.environ, "LOKINFER_E2E_RUNS": str(tmp), "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, str(HERE / "compare.py"), "--run", "syn", *args], cwd=HERE, env=env,
                          capture_output=True, text=True)


@pytest.fixture
def run(tmp_path):
    pytest.importorskip("transformers")  # the normalizer
    d = tmp_path / "syn"
    (d / "results").mkdir(parents=True)
    items, py = [], {}
    for k in range(8):
        text = " ".join(WORDS[k:k + 5])
        it = {"id": f"t{k}", "kind": "tts" if k < 6 else "clip", "text": text, "cls": "sentence", "voice": "",
              "seconds": 2.0}
        if k == 7:
            it["language"] = "auto"
        items.append(it)
        toks = [100 + k, 200 + k, 300 + k, 400 + k, 151645]
        py[it["id"]] = {"text": text.capitalize() + ".", "language": "English", "tokens": toks,
                        "margins": [3.0, 0.01, 2.5, 4.0, 5.0]}
    (d / "items.json").write_text(json.dumps({"items": items}))
    for b in ("python", "python_b", "mac_gpu", "ios_gpu"):
        res = {i: dict(r) for i, r in py.items()}
        if b != "python":
            for r in res.values():
                r.pop("margins")
        if b == "mac_gpu":  # a legitimate near-tie flip at step 1, free continuation after it
            res["t0"]["tokens"] = [100, 999, 998, 151645]
        (d / "results" / f"{b}.json").write_text(json.dumps({"backend": b, "items": res}))
    return tmp_path


def test_clean_passes(run):
    r = _run(run)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads((run / "syn" / "summary.json").read_text())
    assert s["pass"] and s["backends"]["mac_gpu"]["ids"]["near_tie"] == 1


@pytest.mark.parametrize("fault", FAULTS)
def test_injected_fault_fails(run, fault):
    r = _run(run, "--inject", fault)
    assert r.returncode == 1, f"--inject {fault} did not fail:\n{r.stdout}{r.stderr}"
    assert "INJECTED FAULT" in r.stdout and r.stdout.strip().endswith("FAIL")


def test_missing_device_fails(run):
    (run / "syn" / "results" / "ios_gpu.json").unlink()
    r = _run(run)
    assert r.returncode == 1 and "both devices are required" in r.stdout
