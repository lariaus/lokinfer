"""Phase 3 F8: long-audio accuracy, one pass vs quiet-point splits (design open question; QwenLM issue 37 reports
worse quality for 30 min in one pass than with 180 s chunks). WER vs the LibriSpeech human transcripts after Whisper's
EnglishTextNormalizer (jiwer), through the public SpeechToText API on the Mac GPU.
    scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python bench/speech/long_audio_wer.py [s1200 s1800]"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import jiwer  # noqa: E402
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer  # noqa: E402

from lokinfer import _lokinfer as C  # noqa: E402
from models.qwen3_asr import clips  # noqa: E402

MODEL = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"


def main():
    norm = EnglishTextNormalizer({})  # no British -> American spelling map: the same normalization on both sides
    stt = C.speech.SpeechToText.load(str(MODEL), "gpu")
    for case in sys.argv[1:] or ["s1200", "s1800"]:
        x = clips.load(case).astype(np.float32)
        ref = norm(clips.text(case))
        for max_pass in (0.0, 600.0, 300.0, 180.0):
            t = time.perf_counter()
            out = stt.transcribe(x, max_pass_seconds=max_pass)
            dt = time.perf_counter() - t
            w = jiwer.wer(ref, norm(out.text))
            print(f"{case} max_pass {max_pass or 'auto':>5} passes {len(out.passes)} WER {100 * w:.2f} % "
                  f"truncated {out.truncated} time {dt:.1f} s", flush=True)


if __name__ == "__main__":
    main()
