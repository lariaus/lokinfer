"""Shared helpers of the wav2vec2 alignment e2e test (docs/wav2vec2-align-e2e-test.md): paths, run dirs, WAV I/O, the
pass -> <= 30 s chunk split and the CTC forced aligner, both exactly as english-practice's C++ aligner does them."""
import json
import os
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KOKORO = HERE.parent / "kokoro"  # the Kokoro e2e harness (its text corpus)
RUNS = Path(os.environ.get("LOKINFER_E2E_RUNS", ROOT / "e2e-runs" / "wav2vec2_align"))  # git-ignored
SR = 16000
MAX_CHUNK = 30 * SR       # one wav2vec2 call (one attention context)
MIN_PASS = 1600           # the app skips passes shorter than 0.1 s (no emissions, no alignment)
WIDTH = 32
ALPHABET = "|ETAONIHSRDLUMWCFGYPBVK'XJQZ"  # vocab ids 4..31 (0 = <pad> = blank)

BACKENDS = {
    "python": "Python reference (transformers Wav2Vec2ForCTC f32 on MPS, the app's emission script)",
    "python_b": "Python baseline (the same model in fp16 on MPS: the legitimate numeric envelope)",
    "mac_gpu": "lokinfer Mac GPU (lokinfer-wav2vec2 CLI on the exported package)",
}


def arg(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def run_dir(name: str | None) -> Path:
    """`name` given: that run (created). None: the most recently modified run."""
    if name:
        d = RUNS / name
        d.mkdir(parents=True, exist_ok=True)
        return d
    runs = sorted((p for p in RUNS.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime) if RUNS.exists() else []
    if not runs:
        raise SystemExit(f"no run in {RUNS}: pass --run NAME")
    return runs[-1]


def write_wav16(path: Path, x: np.ndarray) -> None:
    """16 kHz mono 16-bit PCM (the model's input grid: int16 / 32768)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes(pcm16(x).tobytes())


def pcm16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(x, np.float64) * 32768), -32768, 32767).astype("<i2")


def read_wav16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return (np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768).astype(np.float32)


def load_items(run: Path) -> list[dict]:
    return json.loads((run / "items.json").read_text())


# ---- the app's emission + alignment rules ----------------------------------------------------------------------------

def frames(n: int) -> int:
    return (n - 400) // 320 + 1


def chunks(n: int, text: str) -> list[tuple[int, int]]:
    """Sample ranges of one pass's wav2vec2 calls: none below 0.1 s or with blank text; otherwise numpy.array_split
    into ceil(n / 30 s) parts, the longer parts first."""
    if n < MIN_PASS or not text.strip():
        return []
    parts = -(-n // MAX_CHUNK)
    length, longer = divmod(n, parts)
    out, b = [], 0
    for i in range(parts):
        m = length + (i < longer)
        out.append((b, b + m))
        b += m
    return out


def letters(token: str) -> str:
    """A word's CTC letters: none for a word with digits or & % $ @ # + = EUR GBP (it stays unaligned); else the
    upper-cased A-Z letters plus inner apostrophes."""
    if any(c in token for c in "0123456789&%$@#+=") or "\u20ac" in token or "\u00a3" in token:
        return ""
    s = ""
    for c in token:
        if "a" <= c <= "z":
            c = c.upper()
        if "A" <= c <= "Z" or (c == "'" and s):
            s += c
    return s.rstrip("'")


_WS = {" ", "\t", "\n", "\v", "\f", "\r", "\x1c", "\x1d", "\x1e", "\x1f", "\x85", "\xa0", "\u1680", "\u2028",
       "\u2029", "\u202f", "\u205f", "\u3000"} | {chr(c) for c in range(0x2000, 0x200b)}


def words_of(text: str) -> list[tuple[int, int, str]]:
    """Whitespace-separated words of the text with their character offsets (the app's tokenizer)."""
    out, i = [], 0
    while i < len(text):
        while i < len(text) and text[i] in _WS:
            i += 1
        if i == len(text):
            break
        b = i
        while i < len(text) and text[i] not in _WS:
            i += 1
        out.append((b, i, text[b:i]))
    return out


def viterbi(em: np.ndarray, labels: list[int], owner: list[int], n_words: int):
    """The app's two-row Viterbi over blank / label states with a wildcard state at both ends (each absorbs unmatched
    speech at the frame's best score). Returns per word (first frame, last frame, score sum, frame count) or None."""
    T = em.shape[0]
    if not labels or len(labels) > T:
        return None
    S = 2 * len(labels) + 3
    symbol = np.zeros(S, np.int64)
    can_skip = np.zeros(S, bool)
    for j, lab in enumerate(labels):
        symbol[2 * j + 2] = lab
        can_skip[2 * j + 2] = j == 0 or lab != labels[j - 1]
    can_skip[-1] = True
    wild = np.zeros(S, bool)
    wild[0] = wild[-1] = True
    em64 = em.astype(np.float64)
    neg = -1e30
    prev = np.full(S, neg)
    prev[0] = 0.0
    back = np.empty((T, S), np.uint8)
    for t in range(T):
        row = em64[t]
        m1 = np.concatenate(([neg], prev[:-1]))
        m2 = np.concatenate(([neg, neg], prev[:-2]))
        b1 = m1 > prev
        best = np.where(b1, m1, prev)
        b2 = can_skip & (m2 > best)
        best = np.where(b2, m2, best)
        back[t] = np.where(b2, 2, np.where(b1, 1, 0))
        # The C++ code's rows with k = 0 / 1 never look below state 0 (the -1e30 pads reproduce that).
        prev = best + np.where(wild, em.astype(np.float64)[t].max(), row[symbol])
    k = S - 1
    for i in (S - 2, S - 3):
        if prev[i] > prev[k]:
            k = i
    if prev[k] <= neg / 2:
        return None
    first = [-1] * n_words
    last = [-1] * n_words
    score = [0.0] * n_words
    count = [0] * n_words
    for t in range(T - 1, -1, -1):
        if 2 <= k < S - 1 and k % 2 == 0:
            j = owner[(k - 2) // 2]
            if j >= 0:
                if last[j] < 0:
                    last[j] = t
                first[j] = t
                score[j] += float(em[t, symbol[k]])
                count[j] += 1
        k -= int(back[t, k])
    return first, last, score, count


def align(text: str, em: np.ndarray, samples: int, start: float = 0.0) -> list[dict]:
    """One pass: words (character offsets into `text`) with start_ms / end_ms / score, None when unaligned. `em` = the
    pass's log-probs [frames, 32] (its chunks' rows concatenated), `samples` = the pass length."""
    labels, owner, aligned, words = [], [], [], []
    for b, e, tok in words_of(text):
        chars = letters(tok)
        if chars:
            if labels:
                labels.append(4)
                owner.append(-1)
            for c in chars:
                labels.append(4 + ALPHABET.index(c))
                owner.append(len(aligned))
            aligned.append(len(words))
        words.append({"start": b, "end": e, "word": tok, "start_ms": None, "end_ms": None, "score": None})
    if em.shape[0]:
        r = viterbi(em, labels, owner, len(aligned))
        if r is not None:
            first, last, score, count = r
            step = samples / SR / em.shape[0]
            for a, w in enumerate(aligned):
                if count[a]:
                    words[w]["start_ms"] = int(np.rint((start + first[a] * step) * 1000))
                    words[w]["end_ms"] = int(np.rint((start + (last[a] + 1) * step) * 1000))
                    words[w]["score"] = float(np.rint(score[a] / count[a] * 1000) / 1000)
    return words
