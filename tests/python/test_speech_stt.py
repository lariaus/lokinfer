"""Phase 3 F3: SpeechToText (src/speech/speech_to_text.cpp) end to end from PCM against the golden reference
(transformers greedy tokens, transcription_only text). Needs the exported model folder
(.venv/bin/python -m models.qwen3_asr.export); docs/impl-notes/phase3-plan.md.

Rule (the model tests' near-tie rule, tests/models/test_qwen3_asr.py): the generated ids equal the reference's, or the
first difference is at a position where the f64 reference's top-2 logit gap is < 0.05; text equality is then required
only when the ids are equal."""
import sys
from pathlib import Path

import numpy as np
import pytest

# Mac-local (in-process lk::speech / Mac binaries, no remote graph): never run in a --device=iphone / serve run, where
# it only duplicates Mac GPU work and, next to a parallel Mac suite, hit GPU timeouts (2026-12-12).
pytestmark = pytest.mark.local_only

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lokinfer import _lokinfer as C  # noqa: E402

S = C.speech
MODEL = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"
NEAR_TIE = 0.05
slow, long = pytest.mark.slow, pytest.mark.long
GPU_CASES = ["s2", "s5", "s10", "s30", "e_1s", "e_noise", "e_short", "e_silence", "e_tone", "e_window", "e_window1",
             pytest.param("s60", marks=slow), pytest.param("s111", marks=slow), pytest.param("s300", marks=slow),
             pytest.param("s1200", marks=long)]
CPU_CASES = ["s2", "s5", "e_short", "e_silence", pytest.param("s10", marks=slow), pytest.param("s30", marks=slow)]


@pytest.fixture(scope="module")
def ref():
    from models.qwen3_asr import clips
    from models.qwen3_asr import reference as R
    return R, clips


def _stt(device):
    if not (MODEL / "manifest.json").exists():
        pytest.skip(f"no model folder at {MODEL} (run: python -m models.qwen3_asr.export)")
    return S.SpeechToText.load(str(MODEL), device)


@pytest.fixture(scope="module")
def gpu():
    return _stt("gpu")


@pytest.fixture(scope="module")
def cpu():
    return _stt("cpu")


def _audio(ref, case):
    R, clips = ref
    try:
        return clips.edge(case) if case.startswith("e_") else clips.load(case)
    except Exception as e:  # noqa: BLE001 - local data
        pytest.skip(f"no audio for {case}: {e}")


def _check(ref, stt, case):
    R, _ = ref
    x = np.ascontiguousarray(_audio(ref, case), dtype=np.float32)
    try:
        r = R.load_ref(case)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no golden data for {case}: {e}")
    out = stt.transcribe(x, keep_token_ids=True)
    assert len(out.passes) == 1, "golden clips fit one pass"
    toks, gold = out.passes[0].tokens, [int(t) for t in r["tokens"]]
    if toks == gold:
        want = R.processor().decode(np.array([gold]), return_format="transcription_only")[0]
        assert out.text == want, case
        return out
    i = next((k for k, (a, b) in enumerate(zip(toks, gold)) if a != b), min(len(toks), len(gold)))
    margin = float(r["g_true/margin"][i]) if i < len(gold) else float("inf")
    assert margin < NEAR_TIE, f"{case}: first difference at token {i}, reference top-2 gap {margin:.3f}"
    return out


@pytest.mark.parametrize("case", GPU_CASES)
def test_gpu_golden(ref, gpu, case):
    _check(ref, gpu, case)


@pytest.mark.parametrize("case", CPU_CASES)
def test_cpu_golden(ref, cpu, case):
    _check(ref, cpu, case)


def test_features_path_equals_pcm_path(ref, gpu):
    R, _ = ref
    x = np.ascontiguousarray(_audio(ref, "s5"), dtype=np.float32)
    F, f = S.log_mel(x)
    p = gpu.transcribe_features(f, F, len(x) / 16000)
    assert p.tokens == gpu.transcribe(x, keep_token_ids=True).passes[0].tokens


def test_48k_stereo_input(ref, gpu):
    # the same speech at 48 kHz stereo (upsampled with our resampler, channels slightly different): same text
    x = np.ascontiguousarray(_audio(ref, "s5"), dtype=np.float32)
    up = S.resample(x, 16000, 48000)
    st = np.stack([up, up * 0.98], axis=1).reshape(-1).astype(np.float32)
    assert gpu.transcribe(st, rate=48000, channels=2).text == gpu.transcribe(x).text


def test_streamed_text_and_limits(ref, gpu):
    x = np.ascontiguousarray(_audio(ref, "s10"), dtype=np.float32)
    pieces = []
    full = gpu.transcribe(x, on_text=pieces.append, fix_repetitions=False)
    assert "".join(pieces).strip() == full.text  # raw deltas = the decode (no repetition here)
    short = gpu.transcribe(x, max_new_tokens=3, keep_token_ids=True)
    assert short.truncated and short.passes[0].generated == 3 and short.passes[0].stop == "max_new_tokens"


def test_context_prompt_runs(ref, gpu):
    x = np.ascontiguousarray(_audio(ref, "s5"), dtype=np.float32)
    out = gpu.transcribe(x, context="LibriSpeech audiobook", keep_token_ids=True)
    assert out.passes[0].prompt_tokens > gpu.transcribe(x, keep_token_ids=True).passes[0].prompt_tokens
    assert out.text


def test_forced_split_joins_with_a_space(ref, gpu):
    x = np.ascontiguousarray(_audio(ref, "s30"), dtype=np.float32)
    out = gpu.transcribe(x, max_pass_seconds=12.0)
    assert len(out.passes) == 3
    assert out.text == " ".join(p.text for p in out.passes if p.text)
    assert abs(sum(p.seconds for p in out.passes) - len(x) / 16000) < 1e-6


def test_bad_inputs_fail_cleanly(ref, gpu):
    x = np.ascontiguousarray(_audio(ref, "s5"), dtype=np.float32)
    F, f = S.log_mel(x)
    with pytest.raises(RuntimeError, match="frames"):
        gpu.transcribe_features(f, F + 1000, 5.0)
    with pytest.raises(RuntimeError, match="max_pass_seconds"):
        gpu.transcribe(x, max_pass_seconds=1e6)


@slow
def test_context_with_long_audio(ref, gpu):
    # code review 2026-11-15: with a context the audio pads start later; a prompt over one 2048-id prefill chunk
    # (> ~156 s of audio) sliced the wrong audio rows and failed
    x = np.ascontiguousarray(_audio(ref, "s300"), dtype=np.float32)
    out = gpu.transcribe(x, context="LibriSpeech audiobook, Kubernetes, kubectl, etcd", keep_token_ids=True)
    assert len(out.passes) == 1 and out.passes[0].stop == "eos" and len(out.text) > 1000


def test_pipelined_decode_same_tokens(ref):
    # phase 3 P5 (opt-in, LOKINFER_STT_PIPELINE=1): the decode-step graph keeps the token on the GPU and one step is
    # queued ahead; the tokens must equal the synchronous loop's exactly (a fresh process: the switch is read at load)
    import json
    import os
    import subprocess
    if not (MODEL / "manifest.json").exists():
        pytest.skip("no model folder")
    code = (
        "import json, sys, numpy as np\n"
        "sys.path.insert(0, %r)\n"
        "from lokinfer import _lokinfer as C\n"
        "from models.qwen3_asr import clips\n"
        "stt = C.speech.SpeechToText.load(%r, 'gpu')\n"
        "out = {}\n"
        "for c in ['s2', 's5', 's10', 'e_silence', 'e_short']:\n"
        "    x = np.ascontiguousarray(clips.edge(c) if c.startswith('e_') else clips.load(c), dtype=np.float32)\n"
        "    o = stt.transcribe(x, keep_token_ids=True)\n"
        "    s = stt.transcribe(x, keep_token_ids=True, max_new_tokens=3)\n"
        "    out[c] = [o.text, [t for p in o.passes for t in p.tokens], [t for p in s.passes for t in p.tokens]]\n"
        "print('RESULT ' + json.dumps(out))\n") % (str(ROOT), str(MODEL))
    res = {}
    for mode in ("0", "1"):
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env=dict(os.environ, LOKINFER_STT_PIPELINE=mode), timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        res[mode] = json.loads(next(line for line in r.stdout.splitlines() if line.startswith("RESULT "))[7:])
    assert res["1"] == res["0"]
