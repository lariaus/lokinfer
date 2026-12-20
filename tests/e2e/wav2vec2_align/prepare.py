"""Step 1: the items of a run: 16 kHz mono PCM16 audio (<run>/audio16/<id>.wav), the text to align, and reference
word timings where they exist (<run>/items.json).

    .venv/bin/python tests/e2e/wav2vec2_align/prepare.py --run NAME

Sources (none of them temporary: all are public and re-downloaded / regenerated on demand):
1. LibriSpeech test-clean (kind "librispeech", CC BY 4.0) with Montreal Forced Aligner word timings: the Hugging Face
   dataset gilkeyio/librispeech-alignments (test_clean parquet, ~350 MB, audio + transcript + word timings, cached by
   huggingface_hub). Utterances of every length picked with a fixed seed (incl. the > 30 s ones: two wav2vec2 calls),
   plus long passes built by joining consecutive utterances of one chapter (~60 s and ~95 s: 3 / 4 calls), plus the
   exact 30 s and 30 s + 1 sample windows of one (1 / 2 calls).
2. Kokoro-generated speech (kind "kokoro"): texts sampled from the Kokoro e2e corpus (tests/e2e/kokoro/texts.json) with
   fixed quotas and seed, the 10 corpus voices in turn, synthesized by the kokoro package (KPipeline, lang 'a'); the
   reference word timings are Kokoro's own (its predicted durations, KPipeline.join_timestamps). Passes over 99 s keep
   their first KPipeline chunks only.
3. Edge clips (kind "edge"): silence, noise, a tone, a pass under 0.1 s (no emissions), exactly 0.1 s, digits-only text,
   text far longer than the audio, blank text.
Audio already in the run is reused (items.json is rewritten).
"""
import io
import json
import os
import random
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402

from common import KOKORO, SR, arg, pcm16, run_dir, words_of, write_wav16  # noqa: E402

SEED = 2026
LS_REPO = "gilkeyio/librispeech-alignments"
LS_FILE = "data/test_clean-00000-of-00001.parquet"
# (min s, max s, count) per length bucket
LS_BUCKETS = [(0, 3, 5), (3, 8, 8), (8, 15, 8), (15, 25, 6), (25, 30, 3), (30, 99, 4)]
LONG = [60, 95]  # joined passes (seconds, at least)
KOKORO_QUOTA = {"word": 3, "phrase": 3, "sentence": 10, "long_sentence": 5, "paragraph": 3, "long_paragraph": 3,
                "edge": 5}
MAX_PASS = 99 * SR  # the app's ASR passes are <= 90 s (its aligner refuses > 100 s)


def _ls_rows() -> list[dict]:
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(LS_REPO, LS_FILE, repo_type="dataset")
    except Exception:  # not cached yet: allow the one download
        os.environ["HF_HUB_OFFLINE"] = "0"
        from huggingface_hub import constants
        constants.HF_HUB_OFFLINE = False
        path = hf_hub_download(LS_REPO, LS_FILE, repo_type="dataset")
    t = pq.read_table(path, columns=["id", "transcript", "words", "audio"]).to_pylist()
    rows = []
    for r in t:
        info = sf.info(io.BytesIO(r["audio"]["bytes"]))
        rows.append({**r, "frames": info.frames, "rate": info.samplerate})
    return rows


def _decode(r: dict) -> np.ndarray:
    import soundfile as sf
    x, rate = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    assert rate == SR and x.ndim == 1
    return x


def _truth_ls(text: str, words: list[dict], offset_s: float = 0.0):
    """MFA word timings -> per text word [start_ms, end_ms] (None if the word lists don't line up)."""
    spoken = [w for w in words if w["word"]]
    tw = words_of(text)
    # MFA writes out-of-lexicon words as <unk> (still timed): they match any word
    if len(spoken) != len(tw) or any(s["word"] != "<unk>" and s["word"].lower() != t[2].lower()
                                     for s, t in zip(spoken, tw)):
        return None
    return [[round((offset_s + s["start"]) * 1000), round((offset_s + s["end"]) * 1000)] for s in spoken]


def librispeech(run) -> list[dict]:
    rows = _ls_rows()
    rng = random.Random(SEED)
    items = []
    for lo, hi, n in LS_BUCKETS:
        pool = sorted((r for r in rows if lo * SR <= r["frames"] < hi * SR), key=lambda r: r["id"])
        for r in sorted(rng.sample(pool, min(n, len(pool))), key=lambda r: r["frames"]):
            x = _decode(r)
            iid = f"ls-{r['id']}"
            write_wav16(run / "audio16" / f"{iid}.wav", x)
            items.append({"id": iid, "kind": "librispeech", "text": r["transcript"], "samples": len(x),
                          "truth": _truth_ls(r["transcript"], r["words"])})
    # joined passes: consecutive utterances of one chapter
    by_id = sorted(rows, key=lambda r: r["id"])
    chapters = {}
    for r in by_id:
        chapters.setdefault(r["id"].rsplit("-", 1)[0], []).append(r)
    order = sorted(chapters)
    rng.shuffle(order)
    used = set()
    for target in LONG:
        for ch in order:
            if ch in used:
                continue
            rs, total = [], 0
            for r in chapters[ch]:
                if total + r["frames"] > MAX_PASS:
                    break
                rs.append(r)
                total += r["frames"]
                if total >= target * SR:
                    break
            if total < target * SR:
                continue
            used.add(ch)
            xs, text, truth, off = [], [], [], 0
            for r in rs:
                x = _decode(r)
                t = _truth_ls(r["transcript"], r["words"], off / SR)
                truth = None if (t is None or truth is None) else truth + t
                xs.append(x)
                text.append(r["transcript"])
                off += len(x)
            x = np.concatenate(xs)
            text = " ".join(text)
            iid = f"lsjoin-{target}s-{ch}"
            write_wav16(run / "audio16" / f"{iid}.wav", x)
            items.append({"id": iid, "kind": "librispeech", "text": text, "samples": len(x), "truth": truth})
            if target == LONG[0] and truth is not None:  # the exact one-call / two-call windows of this pass
                tw = words_of(text)
                for n, name in ((30 * SR, "30s"), (30 * SR + 1, "30s+1")):
                    keep = [k for k, (a, b) in enumerate(truth) if b <= n * 1000 // SR]
                    k_end = keep[-1] + 1 if keep else 0
                    wtext = text[:tw[k_end - 1][1]] if k_end else ""
                    wid = f"lswin-{name}-{ch}"
                    write_wav16(run / "audio16" / f"{wid}.wav", x[:n])
                    items.append({"id": wid, "kind": "librispeech", "text": wtext, "samples": n,
                                  "truth": truth[:k_end]})
            break
    return items


def _truth_kokoro(text: str, toks: list[tuple[int, float, float]]):
    """Kokoro token timestamps (character offset in `text`, start s, end s) -> per text word [start_ms, end_ms]."""
    tw = words_of(text)
    out = [None] * len(tw)
    for pos, s, e in toks:
        for k, (b, en, _) in enumerate(tw):
            if b <= pos < en:
                cur = out[k]
                out[k] = [min(cur[0], round(s * 1000)), max(cur[1], round(e * 1000))] if cur else \
                    [round(s * 1000), round(e * 1000)]
                break
    return out


def kokoro(run) -> list[dict]:
    from kokoro import KPipeline
    from lokinfer import _lokinfer as C
    corpus = json.loads((KOKORO / "texts.json").read_text())
    voices = corpus["voices"]["app"] + corpus["voices"]["other"]
    rng = random.Random(SEED)
    picked = []
    for cls, q in KOKORO_QUOTA.items():
        pool = [t for t in corpus["texts"] if t["cls"] == cls]
        picked += sorted(rng.sample(pool, min(q, len(pool))), key=lambda t: t["id"])
    pipe = KPipeline(lang_code="a", device="cpu")
    items = []
    for i, t in enumerate(picked):
        voice = voices[i % len(voices)]
        pieces, texts, toks, off = [], [], [], 0.0
        for r in pipe(t["text"], voice=voice):
            if r.audio is None:
                continue
            a = r.audio.numpy().astype(np.float32)
            if (off + len(a) / 24000) * SR > MAX_PASS:
                break
            base = sum(len(s) + 1 for s in texts)  # character offset of this chunk in the joined text
            chunk_text = "".join(tk.text + tk.whitespace for tk in r.tokens)
            pos = 0
            for tk in r.tokens:
                p = chunk_text.find(tk.text, pos)
                if p >= 0:
                    pos = p + len(tk.text)
                    if tk.start_ts is not None and tk.end_ts is not None and tk.phonemes:
                        toks.append((base + p, off + tk.start_ts, off + tk.end_ts))
            texts.append(chunk_text.strip())
            pieces.append(a)
            off += len(a) / 24000
        if not pieces:
            print(f"  {t['id']}: no audio, skipped", flush=True)
            continue
        x24 = np.concatenate(pieces)
        x = C.speech.to_model_input(np.ascontiguousarray(x24), 24000, 1)
        x = pcm16(x).astype(np.float32) / 32768
        text = " ".join(texts)
        iid = f"kk-{t['id']}"
        write_wav16(run / "audio16" / f"{iid}.wav", x)
        items.append({"id": iid, "kind": "kokoro", "cls": t["cls"], "voice": voice, "text": text,
                      "samples": len(x), "truth": _truth_kokoro(text, toks)})
        print(f"  {iid} {t['cls']} {len(x) / SR:.1f} s", flush=True)
    return items


def edge(run, speech: np.ndarray, speech_text: str) -> list[dict]:
    rng = np.random.default_rng(SEED)
    cases = [
        ("silence", np.zeros(2 * SR, np.float32), "hello world"),
        ("noise", (rng.standard_normal(3 * SR) * 0.1).astype(np.float32), "the quick brown fox"),
        ("tone", (0.3 * np.sin(2 * np.pi * 440 * np.arange(2 * SR) / SR)).astype(np.float32), "a"),
        ("under-0.1s", speech[:1599], "he"),       # the app skips it: no emissions, every word unaligned
        ("exactly-0.1s", speech[:1600], "he"),
        ("digits-only", speech[:3 * SR], "1 2 3 4 5"),  # words with digits are never aligned
        ("text-too-long", speech[:SR], " ".join(["word"] * 80)),  # more letters than frames: nothing aligned
        ("blank-text", speech[:2 * SR], "   "),
        ("wrong-text", speech[:5 * SR], "this text was never spoken in the clip at all"),
        ("punctuated", speech, speech_text.lower().replace(" ", ", ", 3) + "!"),
    ]
    items = []
    for name, x, text in cases:
        iid = f"edge-{name}"
        x = pcm16(x).astype(np.float32) / 32768
        write_wav16(run / "audio16" / f"{iid}.wav", x)
        items.append({"id": iid, "kind": "edge", "text": text, "samples": len(x), "truth": None})
    return items


def main():
    run = run_dir(arg(sys.argv, "--run"))
    items = librispeech(run)
    print(f"librispeech: {len(items)} items", flush=True)
    first = next(it for it in items if it["kind"] == "librispeech" and 5 * SR < it["samples"] < 15 * SR)
    from common import read_wav16
    items += edge(run, read_wav16(run / "audio16" / f"{first['id']}.wav"), first["text"])
    items += kokoro(run)
    (run / "items.json").write_text(json.dumps(items, indent=1))
    kinds = {}
    for it in items:
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
    print(f"{run}: {len(items)} items {kinds}, {sum(it['samples'] for it in items) / SR / 60:.1f} min of audio")


if __name__ == "__main__":
    main()
