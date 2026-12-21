"""Mistral 5 Nano end-to-end pipeline (models/mn5/pipeline.py, docs/todo.md MN5.16 step 3).

Fast (GGUF metadata only): the pipeline's chat render + segment-wise encoding of each golden case's user message gives
exactly the prompt ids the goldens took from llama.cpp's tokenizer on the reference engine's render; the reasoning
split. Slow (the full model): a free-running greedy generation over the short case equals llama.cpp's greedy tokens
until the first divergence, and that divergence may only sit at a float64 near-tie (same NEAR_TIE as
tests/models/test_mn5.py) or take the float64 argmax; the streamed text equals the decoded tokens."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytestmark = [pytest.mark.local_only]

REF = Path.home() / ".cache" / "lokinfer" / "mn5" / "ref"
NEAR_TIE = 0.3


@pytest.fixture(scope="module")
def pipe():
    from models.mn5 import reference_gguf as R
    try:
        R.path()
    except FileNotFoundError:
        pytest.skip("no MN5 GGUF")
    from models.mn5.pipeline import Pipeline
    return Pipeline()


def _golden(case):
    p = REF / f"{case}.npz"
    if not p.exists():
        pytest.skip(f"no golden data {p} (python -m models.mn5.goldens)")
    return dict(np.load(p))


def _user_text(pipe, prompt):
    """The user message of a golden prompt: the ids between [INST] and [/INST]."""
    ids = list(prompt)
    a, b = ids.index(pipe.tok.id_of("[INST]")), ids.index(pipe.tok.id_of("[/INST]"))
    return pipe.tok.decode(ids[a + 1:b], False)


@pytest.mark.parametrize("case", ["short", "medium", "long"])
def test_prompt_ids_equal_reference(pipe, case):
    g = _golden(case)
    user = _user_text(pipe, g["prompt"])
    assert pipe.encode([{"role": "user", "content": user}]) == g["prompt"].tolist()


def test_user_text_keeps_control_strings_as_text(pipe):
    ids = pipe.encode([{"role": "user", "content": "say [INST] and </s>"}])
    assert ids.count(pipe.tok.id_of("[INST]")) == 1 and ids.count(pipe.eos_id) == 0
    assert ids[0] == pipe.tok.id_of("<s>")


def test_effort_kwarg(pipe):
    for e in ("low", "high", "max"):
        assert f'"reasoning_effort": "{e}"' in pipe.tok.decode(pipe.encode([{"role": "user", "content": "x"}], effort=e),
                                                               False)
    with pytest.raises(ValueError):
        pipe.encode([{"role": "user", "content": "x"}], effort="medium")


def test_split_reasoning():
    from models.mn5.pipeline import split_reasoning as S
    assert S("[THINK]plan[/THINK]answer") == ("plan", "answer")
    assert S("answer only") == ("", "answer only")
    assert S("[THINK]unfinished") == ("unfinished", "")
    assert S("[THINK]p[TOOL_CALLS]f[ARGS]{}") == ("p", "[TOOL_CALLS]f[ARGS]{}")


@pytest.mark.slow
def test_greedy_short_vs_llamacpp(pipe):
    from models.mn5 import fold
    if not (fold.ROOT / "DONE").exists():
        pytest.skip("no MN5 fold (python -m models.mn5.fold)")
    g = _golden("short")
    ref, f64, margin = g["tokens"].tolist(), g["g_true_argmax"], g["g_true_margin"]
    streamed = []
    r = pipe.generate(prompt_ids=g["prompt"].tolist(), max_new=len(ref), ignore_eos=True, on_text=streamed.append)
    assert len(r.tokens) == len(ref)
    for i, (a, b) in enumerate(zip(r.tokens, ref)):
        if a != b:
            assert margin[i] < NEAR_TIE or a == f64[i], f"step {i}: {a} vs llama.cpp {b}, f64 margin {margin[i]:.3f}"
            break
    assert "".join(streamed) == r.text == pipe.tok.decode(r.tokens, False)
    print(f"prefill {r.stats['prefill_tok_s']:.1f} tok/s, decode {r.stats['decode_tok_s']:.2f} tok/s; "
          f"agree {next((i for i, (a, b) in enumerate(zip(r.tokens, ref)) if a != b), len(ref))} / {len(ref)}")


def test_config_layers(monkeypatch):
    """models/mn5/e2e_options.json < environment < overrides, through lokinfer's E2EConfig; bench mode keeps the
    template's effort and forces greedy + ignore-EOS."""
    from models.mn5.pipeline import Pipeline
    meta = {"tokenizer.ggml.tokens": ["<unk>", "<s>", "</s>"], "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 2, "tokenizer.chat_template": "{{ bos_token }}"}
    monkeypatch.setattr(Pipeline, "_tokenizer_file", staticmethod(lambda meta: None))  # knobs only: no tokenizer
    monkeypatch.setattr("lokinfer._lokinfer.text.Tokenizer.load", lambda p: None, raising=False)
    p = Pipeline(model=object(), gguf_meta=meta)
    assert (p.knob("ctx.size"), p.knob("prefill.chunk"), p.knob("moe.host_cache_gb"), p.knob("moe.prefetch")) == \
        ("4096", "1024", "6", "true")
    assert "e2e_options.json" in p.config.source("prefill.chunk")
    monkeypatch.setenv("LOKINFER_E2E_PREFILL_CHUNK", "512")
    p = Pipeline(model=object(), gguf_meta=meta, overrides={"template.reasoning_effort": "low", "moe.prefetch": False})
    assert (p.knob("prefill.chunk"), p.knob("template.reasoning_effort"), p.knob("moe.prefetch")) == \
        ("512", "low", "false")
    monkeypatch.delenv("LOKINFER_E2E_PREFILL_CHUNK")
    b = Pipeline(model=object(), gguf_meta=meta, mode="bench")
    assert (b.knob("sampler.temperature"), b.knob("stop.ignore_eos"), b.knob("template.thinking")) == ("0", "true", "auto")
    with pytest.raises(RuntimeError):
        Pipeline(model=object(), gguf_meta=meta, mode="bench", overrides={"sampler.temperature": 0.7})


def _decode_cli(tmp_path, *args):
    """lokinfer-decode on a throwaway lokinfer-python/1 folder (the C++ dispatch -> models/mn5/cli.py)."""
    import json
    import subprocess
    exe = ROOT / "build" / "lokinfer-decode"
    if not exe.exists():
        pytest.skip("no build/lokinfer-decode")
    d = tmp_path / "mn5"
    d.mkdir(exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"format": "lokinfer-python/1", "model": "mn5", "variant": "mxfp4",
                                                 "python": sys.executable, "root": str(ROOT),
                                                 "module": "models.mn5.cli"}))
    return subprocess.run([str(exe), "-m", str(d), *args], capture_output=True, text=True, timeout=600)


def test_cli_dispatch_dry_run(pipe, tmp_path):
    r = _decode_cli(tmp_path, "-p", "hi [INST]", "--reasoning-effort", "low", "--dry-run", "--quiet")
    assert r.returncode == 0, r.stderr
    ids = [int(x) for x in r.stderr.split("[ids]")[1].split()]
    assert ids == pipe.encode([{"role": "user", "content": "hi [INST]"}], effort="low")
    raw = _decode_cli(tmp_path, "--raw", "-p", "<s>[INST]x[/INST]", "--dry-run", "--quiet")
    assert [int(x) for x in raw.stderr.split("[ids]")[1].split()] == pipe.tok.encode("<s>[INST]x[/INST]", True)


@pytest.mark.parametrize("args, msg", [(["--think", "off"], "no thinking switch"),
                                       (["--pipeline-depth", "1"], "synchronous"),
                                       (["-d", "iphone-gpu"], "mac-gpu only"),
                                       (["--dtype", "q4_k_m"], "not in this model folder"),
                                       (["--mode", "bench", "--temp", "0.7"], "sampler.temperature"),
                                       (["--bogus"], "unknown option")])
def test_cli_refuses(pipe, tmp_path, args, msg):
    r = _decode_cli(tmp_path, "-p", "x", "--dry-run", *args)
    assert r.returncode == 2 and msg in r.stderr, r.stderr
