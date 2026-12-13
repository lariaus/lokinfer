"""S6: the speech-to-text E2E knobs (lk::text::E2EConfig through lokinfer-transcribe): the model folder's
e2e_options.json defaults per device, the precedence built-in < model < --config < LOKINFER_E2E_* < flags (every pair of
layers), the override warning, the model-declared bench constraints (to EOS, no encoder cache, no lossy knob), the
config hash, and that each knob reaches SpeechToText. Details doc "E2E Pipeline Configurable"."""
import itertools
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

# Mac-local (in-process lk::speech / Mac binaries, no remote graph): never run in a --device=iphone / serve run, where
# it only duplicates Mac GPU work and, next to a parallel Mac suite, hit GPU timeouts (2026-12-12).
pytestmark = pytest.mark.local_only

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BIN = Path(os.environ.get("LOKINFER_BUILD_DIR", ROOT / "build")) / "lokinfer-transcribe"
MODEL = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"


@pytest.fixture(scope="module", autouse=True)
def built():
    if not BIN.exists():
        pytest.skip(f"{BIN} not built")
    if not (MODEL / "e2e_options.json").exists():
        pytest.skip("model folder without e2e_options.json (python -m models.qwen3_asr.export --text-only)")


def run(*args, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith("LOKINFER_E2E_")}
    e.update(env or {})
    return subprocess.run([str(BIN), "--model", str(MODEL), *map(str, args)], capture_output=True, text=True, env=e,
                          timeout=600)


def cfg(*args, env=None):
    r = run("--print-config", *args, env=env)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    return d["config"], d["hash"], r.stderr


def test_model_defaults():
    c, _, _ = cfg()
    assert c["asr.language"] == {"value": "English", "source": "model e2e_options.json [*]"}
    assert c["ctx.size"] == {"value": "25600", "source": "model e2e_options.json [mac-gpu]"}
    assert c["decode.pipeline_depth"]["value"] == "0" and c["media.cache"]["value"] == "false"
    assert (c["asr.max_new_base"]["value"], c["asr.max_new_per_second"]["value"]) == ("128", "8")
    assert c["asr.pass_seconds"] == {"value": "0", "source": "builtin"}


# one value per layer for asr.language; the higher layer must win, and overriding a user layer (file / env) warns
LAYERS = {
    "model": None,  # e2e_options.json: English
    "file": "French",
    "env": "German",
    "cli": "Spanish",
}


@pytest.mark.parametrize("lo,hi", list(itertools.combinations(["builtin", "model", "file", "env", "cli"], 2)))
def test_precedence_every_pair(tmp_path, lo, hi):
    """10 pairs of the 5 layers: only `lo` and `hi` set (builtin / model are always present underneath)."""
    args, env = [], {}
    for layer in (lo, hi):
        if layer == "file":
            p = tmp_path / "c.json"
            p.write_text(json.dumps({"asr.language": LAYERS["file"]}))
            args += ["--config", p]
        elif layer == "env":
            env["LOKINFER_E2E_ASR_LANGUAGE"] = LAYERS["env"]
        elif layer == "cli":
            args += ["--language", LAYERS["cli"]]
    c, _, err = cfg(*args, env=env)
    want = {"builtin": "English", "model": "English"}.get(hi, LAYERS.get(hi))
    assert c["asr.language"]["value"] == want
    if lo in ("file", "env"):  # a user layer was overridden: one warning line naming both
        assert f"asr.language = {want}" in err and "overrides" in err and LAYERS[lo] in err
    else:
        assert "overrides" not in err


def test_flags_map_to_knobs(tmp_path):
    f = tmp_path / "ctx.txt"
    f.write_text("Kubernetes, kubectl")
    c, _, _ = cfg("--context-file", f, "--max-new-tokens", 7, "--max-pass-seconds", 30, "--no-fix-repetitions",
                  "-c", 4096, "--pipeline-depth", 1, "--media-cache", "--opt", "asr.max_new_base=64")
    assert c["asr.context"]["value"] == "Kubernetes, kubectl" and c["asr.context"]["source"] == "cli --context-file"
    assert c["gen.max_output_tokens"]["value"] == "7" and c["asr.pass_seconds"]["value"] == "30"
    assert c["asr.fix_repetitions"]["value"] == "false" and c["ctx.size"]["value"] == "4096"
    assert c["decode.pipeline_depth"]["value"] == "1" and c["media.cache"]["value"] == "true"
    assert c["asr.max_new_base"] == {"value": "64", "source": "cli --opt asr.max_new_base"}


def test_bench_constraints():
    c, _, _ = cfg("--mode", "bench")
    assert c["stop.ignore_eos"]["value"] == "false" and c["media.cache"]["value"] == "false"
    for bad in (["--max-pass-seconds", 10],            # lossy
                ["--media-cache"],                      # forced off
                ["--opt", "stop.ignore_eos=true"],      # forced: to EOS like the reference
                ["--opt", "sampler.temperature=0.7"]):  # forced greedy
        r = run("--print-config", "--mode", "bench", *bad)
        assert r.returncode == 2, bad
        assert "not allowed in mode bench" in r.stderr or "is lossy" in r.stderr, r.stderr
    assert run("--print-config", "--mode", "bench", "--no-media-cache").returncode == 0  # == the forced value


def test_invalid_values_exit_2(tmp_path):
    assert run("--print-config", "--opt", "nope.knob=1").returncode == 2
    assert run("--print-config", "--pipeline-depth", 3).returncode == 2
    assert run("--print-config", "-c", "lots").returncode == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"asr.unknown": 1}))
    assert run("--print-config", "--config", bad).returncode == 2
    assert run("--print-config", "--mode", "chat").returncode == 2


def test_hash_identifies_the_config():
    _, h1, _ = cfg()
    _, h2, _ = cfg()
    _, h3, _ = cfg("--language", "auto")
    _, h4, _ = cfg("--quiet")
    assert h1 == h2 == h4 and h1 != h3


@pytest.fixture(scope="module")
def s5(tmp_path_factory):
    from models.qwen3_asr import clips
    p = tmp_path_factory.mktemp("cfg") / "s5.wav"
    x = clips.load("s5").astype(np.float32)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(np.clip(np.round(x * 32768), -32768, 32767).astype("<i2").tobytes())
    return p


def _stats(tmp_path, *args):
    st = tmp_path / "st.json"
    r = run("--quiet", "--stats-json", st, *args)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip(), json.loads(st.read_text())[0]


def test_knobs_reach_speech_to_text(s5, tmp_path):
    """Each knob changes what it should (and only that): the output cap rule, the forced cap, the pipeline depth
    (exact: same text), the encoder cache (exact), the capacity (too small -> a clear error)."""
    base, sb = _stats(tmp_path, s5)
    assert sb["generated_tokens"] > 10 and not sb["truncated"]
    _, s = _stats(tmp_path, "--max-new-base", 3, "--max-new-per-second", 0, s5)
    assert s["generated_tokens"] == 3 and s["truncated"]
    _, s = _stats(tmp_path, "--max-new-tokens", 5, s5)
    assert s["generated_tokens"] == 5
    for extra in (["--pipeline-depth", 1], ["--media-cache"], ["-c", 1024]):
        out, s = _stats(tmp_path, *extra, s5)
        assert out == base, extra
        assert s["config_hash"] != sb["config_hash"]
    r = run("--quiet", "-c", 64, s5)
    assert r.returncode == 1 and "no room for audio" in r.stderr, r.stderr


def test_every_knob_is_documented():
    """The registry and docs/text-pipeline.md "Knobs" agree (every resolved key appears in the table)."""
    c, _, _ = cfg()
    doc = (ROOT / "docs" / "text-pipeline.md").read_text()
    table = doc[doc.index("## Knobs"):doc.index("## CLIs")]
    for key in c:
        group, name = key.split(".", 1)
        assert f"`{key}`" in table or (f"`{group}." in table and name in table), key
