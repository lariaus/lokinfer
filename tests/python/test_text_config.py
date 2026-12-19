"""E2E pipeline configuration (details doc "E2E Pipeline Configurable"): precedence built-in < model default < config
file < environment < CLI, the override warning, bench-mode constraints, and the config hash. Driven through
lokinfer-decode --print-config (no model run)."""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "build" / "lokinfer-decode"
MODEL = "llama-3.2-1b-instruct"
pytestmark = pytest.mark.local_only


@pytest.fixture(scope="module", autouse=True)
def built():
    if not BIN.exists():
        pytest.skip("lokinfer-decode not built")
    d = Path.home() / ".cache" / "lokinfer" / "models" / MODEL
    if not (d / "e2e_options.json").exists():
        pytest.skip("model folder without e2e_options.json (re-export)")


def run(*args, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith("LOKINFER_E2E_")}
    e.update(env or {})
    r = subprocess.run([str(BIN), "-m", MODEL, "--print-config", *args], capture_output=True, text=True, env=e,
                       timeout=60)
    return r


def cfg(*args, env=None):
    r = run(*args, env=env)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout), r.stderr


def test_builtin_and_model_defaults():
    c, _ = cfg()
    assert c["config"]["sampler.min_p"] == {"value": "0", "source": "builtin"}
    assert c["config"]["sampler.temperature"]["value"] == "0.6"  # generation_config.json, imported at export
    assert c["config"]["sampler.temperature"]["source"].startswith("model")


LAYERS = ["model", "file", "env", "cli"]


@pytest.mark.parametrize("low, high", [(a, b) for i, a in enumerate(LAYERS) for b in LAYERS[i + 1:]])
def test_precedence_pairs(tmp_path, low, high):
    """For every pair of layers the higher one wins (the model layer sets top_p = 0.9 for this model)."""
    vals = {"model": "0.9", "file": "0.81", "env": "0.82", "cli": "0.83"}
    args, env = [], {}
    for layer in (low, high):
        if layer == "file":
            p = tmp_path / "c.json"
            p.write_text(json.dumps({"sampler.top_p": float(vals["file"])}))
            args += ["--config", str(p)]
        elif layer == "env":
            env["LOKINFER_E2E_SAMPLER_TOP_P"] = vals["env"]
        elif layer == "cli":
            args += ["--top-p", vals["cli"]]
    c, err = cfg(*args, env=env)
    assert float(c["config"]["sampler.top_p"]["value"]) == float(vals[high])
    if low in ("file", "env"):  # overriding an explicit user layer warns; overriding model defaults does not
        assert f"e2e option sampler.top_p = {vals[high] if high != 'file' else '0.81'}" in err and "overrides" in err
    else:
        assert "overrides" not in err


def test_empty_env_is_unset():
    c, _ = cfg(env={"LOKINFER_E2E_SAMPLER_TOP_P": ""})
    assert c["config"]["sampler.top_p"]["source"].startswith("model")


def test_bench_mode_forces_and_rejects():
    c, _ = cfg("--mode", "bench")
    assert c["config"]["sampler.temperature"]["value"] == "0" and c["config"]["stop.ignore_eos"]["value"] == "true"
    assert run("--mode", "bench", "--temp", "0.7").returncode == 2
    assert run("--mode", "bench", "--greedy").returncode == 0  # the forced value itself is fine


def test_invalid_values_rejected():
    assert run("--opt", "ctx.size=lots").returncode == 2
    assert run("--opt", "no.such=1").returncode == 2
    assert run("--opt", "decode.pipeline_depth=3").returncode == 2


def test_hash_changes_with_knobs_not_ux():
    a, _ = cfg()
    b, _ = cfg("--top-p", "0.5")
    c, _ = cfg("--no-stream")
    assert a["hash"] != b["hash"] and a["hash"] == c["hash"] and len(a["hash"]) == 64


def test_think_flag_sets_the_knob():
    c, _ = cfg("--think", "on")
    assert c["config"]["template.thinking"]["value"] == "on"
    assert run("--think", "maybe").returncode != 0  # enum: auto | on | off
