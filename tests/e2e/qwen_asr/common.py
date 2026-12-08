"""Shared helpers of the Qwen3-ASR speech-to-text e2e test (paths, run dirs, items, WAV I/O, text normalization, WER).
docs/qwen-asr-e2e-test.md."""
import json
import os
import re
import unicodedata
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KOKORO = HERE.parent / "kokoro"  # the Kokoro e2e harness (its corpus, its copy of the app's TTS model code)
RUNS = Path(os.environ.get("LOKINFER_E2E_RUNS", ROOT / "e2e-runs" / "qwen_asr"))  # git-ignored (recordings are private)
SR = 16000  # every backend gets the same 16 kHz mono float32 PCM (audio16/<id>.wav)

# backend key -> label
BACKENDS = {
    "python": "Python reference (transformers native Qwen3-ASR, MPS, f16, greedy; pipeline_reference.offline)",
    "python_b": "Python baseline (the same, bf16 = the checkpoint's own precision)",
    "python_app": "english-practice's code (qwen_asr_model.transcribe; default requests only, informational)",
    "mac_gpu": "lokinfer Mac GPU (SpeechToText, the shipped model folder)",
    "ios_gpu": "lokinfer iPhone GPU (the whole lk::text pipeline in LokiHost: audio in, text out on the phone)",
}


def iphone_udid() -> str:
    from lokinfer import localconfig
    return localconfig.require("iphone_udid")


def arg(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def run_dir(name: str | None) -> Path:
    """`name` given: that run (created). None: the most recently modified run."""
    if name:
        d = RUNS / name
        d.mkdir(parents=True, exist_ok=True)
        return d
    runs = sorted((p for p in RUNS.glob("*") if p.is_dir()), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit("no run yet: start with prepare.py --run NAME")
    return runs[-1]


def load_items(run: Path) -> list[dict]:
    """items.json: one entry per request: {id, kind: "tts" | "clip" | "edge" | "recording", text (tts / clip: the
    original), cls, voice, seconds, [audio: the audio16 id when not the id (variants)], [context], [language: "auto"],
    [mac_only], ...}."""
    return json.loads((run / "items.json").read_text())["items"]


def write_wav(path: Path, audio: np.ndarray, rate: int, f32: bool = False) -> None:
    """16-bit PCM (the app's TTS encoding) or 32-bit float (IEEE, format 3: written by hand, `wave` can't)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(audio, np.float32).reshape(-1)
    if not f32:
        x = np.clip(np.rint(np.nan_to_num(a.astype(np.float64) * 2.0**31)), -(2.0**31), 2.0**31 - 1).astype(np.int64)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((x >> 16).astype(np.int16).tobytes())
        return
    import struct
    data = a.astype("<f4").tobytes()
    hdr = (b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " +
           struct.pack("<IHHIIHH", 16, 3, 1, rate, rate * 4, 4, 32) + b"data" + struct.pack("<I", len(data)))
    path.write_bytes(hdr + data)


def read_audio16(run: Path, item) -> np.ndarray:
    """The shared model input of an item (an item dict, or an audio id): 16 kHz mono float32."""
    from lokinfer import _lokinfer as C
    aid = item.get("audio", item["id"]) if isinstance(item, dict) else item
    rate, pcm = C.speech.read_wav_file(str(run / "audio16" / f"{aid}.wav"))
    assert rate == SR and pcm.shape[1] == 1, (rate, pcm.shape)
    return np.ascontiguousarray(pcm[:, 0], np.float32)


def results_path(run: Path, backend: str) -> Path:
    return run / "results" / f"{backend}.json"


def load_results(run: Path, backend: str) -> dict:
    p = results_path(run, backend)
    return json.loads(p.read_text()) if p.exists() else {"backend": backend, "label": BACKENDS[backend], "items": {}}


def save_results(run: Path, backend: str, res: dict) -> None:
    p = results_path(run, backend)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    os.replace(tmp, p)


# --- comparing transcripts ------------------------------------------------------------------------------------------
# Normalization: the Open ASR Leaderboard's (Whisper's EnglishTextNormalizer: case, punctuation, contractions, numbers
# "twenty five" -> "25", currencies, British -> American is skipped here). Writing differences ("Mr." / "mister",
# "5%" / "five percent") are not recognition errors; the raw strings are compared too (exact match).

_norm = None


def normalize(text: str) -> str:
    global _norm
    if _norm is None:
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
        _norm = EnglishTextNormalizer({})
    t = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", _norm(t)).strip()


def word_errors(ref: str, hyp: str) -> tuple[int, int]:
    """(word edit distance S + D + I, reference word count) of the NORMALIZED texts."""
    r, h = normalize(ref).split(), normalize(hyp).split()
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        prev = cur
    return prev[-1], len(r)


def wer(ref: str, hyp: str) -> float:
    e, n = word_errors(ref, hyp)
    return e / n if n else (0.0 if not normalize(hyp) else 1.0)


def corpus_wer(pairs) -> float:
    """Total errors / total reference words over (ref, hyp) pairs (the standard corpus WER, not a mean of ratios)."""
    e = n = 0
    for ref, hyp in pairs:
        a, b = word_errors(ref, hyp)
        e, n = e + a, n + b
    return e / n if n else 0.0
