"""The wav2vec2 alignment e2e harness's helpers (tests/e2e/wav2vec2_align/common.py, compare.py): the app's pass split,
word letters and CTC forced aligner on hand-made emissions, and the compare rules. docs/wav2vec2-align-e2e-test.md."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e" / "wav2vec2_align"))
import common as C  # noqa: E402
import compare  # noqa: E402


def test_chunks_like_the_app():
    assert C.chunks(1599, "a") == [] and C.chunks(16000, "   ") == []
    assert C.chunks(1600, "a") == [(0, 1600)]
    assert C.chunks(480000, "a") == [(0, 480000)]
    assert C.chunks(480001, "a") == [(0, 240001), (240001, 480001)]  # numpy.array_split: longer parts first
    parts = C.chunks(1_560_000, "a")
    assert len(parts) == 4 and parts[-1][1] == 1_560_000 and all(e - b <= 480000 for b, e in parts)
    assert parts == [(int(a[0]), int(a[-1]) + 1) for a in np.array_split(np.arange(1_560_000), 4)]


def test_letters():
    assert C.letters("Don't,") == "DON'T"
    assert C.letters("'em") == "EM" and C.letters("dogs'") == "DOGS"
    assert C.letters("42") == "" and C.letters("$5") == "" and C.letters("a&b") == "" and C.letters("\u20ac3") == ""
    assert C.letters("--") == ""


def _emissions(path: list[int], peak=-0.01, floor=-8.0):
    em = np.full((len(path), 32), floor, np.float32)
    em[np.arange(len(path)), path] = peak
    return em


def test_align_clear_path():
    """Frames spell `_ H I _ | _ Y O U _` (blank = 0, | = 4): each word lands on its letters' frames."""
    ids = {c: 4 + C.ALPHABET.index(c) for c in C.ALPHABET}
    path = [0, ids["H"], ids["I"], 0, 4, 0, ids["Y"], ids["O"], ids["U"], 0]
    em = _emissions(path)
    n = (len(path) - 1) * 320 + 400
    words = C.align("hi, you 42", em, n)
    step = n / C.SR / len(path) * 1000
    assert [w["word"] for w in words] == ["hi,", "you", "42"]
    assert words[0]["start_ms"] == round(1 * step) and words[0]["end_ms"] == round(3 * step)
    assert words[1]["start_ms"] == round(6 * step) and words[1]["end_ms"] == round(9 * step)
    assert words[2]["start_ms"] is None  # digits: never aligned
    assert abs(words[0]["score"] - (-0.01)) < 1e-6


def test_align_refuses_impossible():
    em = _emissions([0] * 5)
    assert all(w["start_ms"] is None for w in C.align("abcdefgh", em, 1680))  # more labels than frames
    assert all(w["start_ms"] is None for w in C.align("a", np.zeros((0, 32), np.float32), 1000))


def _res(scores):
    return {"x": {"words": [{"word": f"w{i}", "start_ms": 0 if s is not None else None,
                             "end_ms": 20 if s is not None else None, "score": s} for i, s in enumerate(scores)]}}


def test_threshold_flips_band():
    items = [{"id": "x"}]
    ref = _res([-5.007, -1.0])
    near = _res([-4.999, -1.0])
    far = _res([-4.5, -1.0])
    assert compare.pair_stats(near, ref, items)["threshold_flips"] == 1
    assert compare.pair_stats(near, ref, items, band=0.26)["threshold_flips"] == 0  # inside the envelope
    assert compare.pair_stats(far, ref, items, band=0.26)["threshold_flips"] == 1
    assert compare.pair_stats(_res([None, -1.0]), ref, items)["aligned_one_only"] == 1
