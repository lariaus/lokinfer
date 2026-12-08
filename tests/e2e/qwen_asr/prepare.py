"""Step 1: the audio items of a run, as the shared 16 kHz mono float32 model input (<run>/audio16/<audio>.wav).

    .venv/bin/python tests/e2e/qwen_asr/prepare.py --run NAME [--recordings DIR] [--n 50] [--long]

1. TTS items (kind "tts"): N texts sampled from the Kokoro e2e corpus (tests/e2e/kokoro/texts.json) with fixed per-class
   quotas and a fixed seed (the same texts every run), voices cycled over all 10 corpus voices; synthesized with the
   Python Kokoro exactly as english-practice does it (KPipeline lang 'a' chunks, the app's kokoro_model.infer per chunk,
   chunks concatenated; the Kokoro harness's code and seeds), written as the app's 24 kHz 16-bit WAV
   (audio_tts/<id>.wav), then converted to 16 kHz by lokinfer's front end (speech.to_model_input).
2. Recording items (kind "recording"), only with --recordings DIR: every audio file in DIR (m4a / wav / mp3 / ...),
   checked against DIR/SHA256SUMS when it exists (a mismatch stops the run), decoded by ffmpeg to float32 at the file's
   own rate and channel count, converted to 16 kHz mono by lokinfer's front end. They are the user's private
   recordings: they stay in the git-ignored run directory.
3. Clip items (kind "clip", S5): the LibriSpeech test-clean clips of every scenario length (models/qwen3_asr/clips.py:
   s2 s5 s10 s30 s60 s111 s300; --long adds s1200 = one 20 min pass on the Mac, beyond the iPhone's one-pass capacity:
   Mac only), their text LibriSpeech's transcript (the last utterance may be cut by the pause cut: accuracy is judged
   relative to the reference, as for TTS).
4. Edge items (kind "edge"): clips.EDGE (0.3 s, 1 s, exactly one / one + 1 encoder window, silence, noise, a tone).
5. Request variants (S5; an item's "context" / "language" fields, the same audio as its base item): the S1 golden
   contexts (tests/data/audio/qwen3_asr/contexts.json) on s10 (short glossary, long ~1000-token prose), the long prose
   as an unrelated context on 3 TTS sentences, and the detected language ("language": "auto") on s2, s10 and 4 TTS
   items. Everything else is the default request (English forced, no context).
Every backend then transcribes the same audio16 PCM, so the comparison tests the model, not two different resamplers
(the resampler is checked separately: tests/python/test_speech_frontend.py).
Writes <run>/items.json. Audio already in the run (audio16/<id>.wav) is reused, so a rerun is quick.
"""
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402

from common import KOKORO, ROOT, SR, arg, run_dir, write_wav  # noqa: E402

sys.path.insert(0, str(ROOT))
QUOTA = {"word": 4, "phrase": 4, "sentence": 15, "long_sentence": 9, "paragraph": 5, "long_paragraph": 4, "edge": 9}
SEED = 2026
TTS_SR = 24000
AUDIO_EXT = {".m4a", ".wav", ".mp3", ".aac", ".flac", ".ogg", ".opus", ".webm", ".caf", ".aiff", ".mp4"}


def sample_texts(n: int) -> list[dict]:
    corpus = json.loads((KOKORO / "texts.json").read_text())
    voices = corpus["voices"]["app"] + corpus["voices"]["other"]
    quota = dict(QUOTA)
    scale = n / sum(quota.values())
    if scale != 1:
        quota = {c: max(1, round(q * scale)) for c, q in quota.items()}
    rng = random.Random(SEED)
    picked = []
    for cls, q in quota.items():
        pool = [t for t in corpus["texts"] if t["cls"] == cls]
        picked += sorted(rng.sample(pool, min(q, len(pool))), key=lambda t: t["id"])
    return [{**t, "voice": voices[i % len(voices)], "corpus_voice": t["voice"]} for i, t in enumerate(picked)]


def _kokoro_model():
    spec = importlib.util.spec_from_file_location("kokoro_app_model", KOKORO / "kokoro_model.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _snapshot_dir() -> Path:
    """The app's resolveKokoroSnapshotDir(): the HF cache's refs/main snapshot (the Kokoro harness's prepare.py)."""
    from huggingface_hub.constants import HF_HUB_CACHE
    repo = Path(HF_HUB_CACHE) / "models--hexgrad--Kokoro-82M"
    return repo / "snapshots" / (repo / "refs" / "main").read_text().strip()


def synthesize(texts: list[dict], run: Path) -> list[dict]:
    """The Kokoro harness's prepare.py + python backend, inline: KPipeline(lang 'a', model=False) chunks, vocab ids
    without the 0 pads, ref_s = pack row len(phonemes) - 1, kokoro_model.infer(ids, ref_s bytes, 1, seed) per chunk."""
    from kokoro import KPipeline
    km = _kokoro_model()
    snap = _snapshot_dir()
    km.load(os.path.dirname(importlib.util.find_spec("kokoro").origin), str(snap / "config.json"),
            str(snap / "kokoro-v1_0.pth"))
    vocab = json.loads((snap / "config.json").read_text())["vocab"]
    pipeline = KPipeline(lang_code="a", model=False)
    packs, items = {}, []
    for i, t in enumerate(texts):
        if t["voice"] not in packs:
            packs[t["voice"]] = pipeline.load_voice(t["voice"]).numpy().astype(np.float32)
        pieces = []
        for k, r in enumerate(x for x in pipeline(t["text"]) if x.phonemes):
            ids = [vocab[c] for c in r.phonemes if c in vocab]
            ref_s = packs[t["voice"]][len(r.phonemes) - 1, 0]
            raw = km.infer(ids, ref_s.astype(np.float32).tobytes(), 1, 3_000_000 + 64 * i + k)
            pieces.append(np.frombuffer(raw, np.float32))
        if not pieces:
            print(f"  {t['id']}: no audio (no phonemes), skipped", flush=True)
            continue
        audio = np.concatenate(pieces)
        write_wav(run / "audio_tts" / f"{t['id']}.wav", audio, TTS_SR)
        items.append({"id": t["id"], "kind": "tts", "text": t["text"], "cls": t["cls"], "voice": t["voice"],
                      "source": t.get("source", ""), "chunks": len(pieces), "src_rate": TTS_SR})
    return items


def _to16k(pcm: np.ndarray, rate: int, channels: int) -> np.ndarray:
    from lokinfer import _lokinfer as C
    return C.speech.to_model_input(np.ascontiguousarray(pcm.reshape(-1), np.float32), rate, channels)


def tts_audio16(items: list[dict], run: Path) -> None:
    from lokinfer import _lokinfer as C
    for it in items:
        rate, pcm = C.speech.read_wav_file(str(run / "audio_tts" / f"{it['id']}.wav"))  # the 16-bit WAV the app plays
        x = _to16k(pcm, rate, pcm.shape[1])
        write_wav(run / "audio16" / f"{it['id']}.wav", x, SR, f32=True)
        it["seconds"] = round(len(x) / SR, 3)


def recordings(src: Path, run: Path) -> list[dict]:
    from lokinfer import _lokinfer as C
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in AUDIO_EXT)
    sums = {}
    if (src / "SHA256SUMS").exists():
        for line in (src / "SHA256SUMS").read_text().splitlines():
            if line.strip():
                h, name = line.split(maxsplit=1)
                sums[name.lstrip("*").strip()] = h
    items = []
    for p in files:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if sums and sums.get(p.name) != h:
            raise SystemExit(f"{p.name}: sha256 {h} does not match SHA256SUMS ({sums.get(p.name)})")
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "x.wav"
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(p), "-c:a", "pcm_f32le",
                            str(wav)], check=True)
            rate, pcm = C.speech.read_wav_file(str(wav))
        x = _to16k(pcm, rate, pcm.shape[1])
        iid = p.stem
        write_wav(run / "audio16" / f"{iid}.wav", x, SR, f32=True)
        items.append({"id": iid, "kind": "recording", "text": "", "cls": "recording", "voice": "", "file": p.name,
                      "sha256": h, "src_rate": rate, "src_channels": int(pcm.shape[1]),
                      "seconds": round(len(x) / SR, 3)})
        print(f"  {p.name}: {rate} Hz x {pcm.shape[1]}, {len(x) / SR:.1f} s", flush=True)
    return items


CLIPS = ("s2", "s5", "s10", "s30", "s60", "s111", "s300")


def clip_items(run: Path, long: bool) -> list[dict]:
    from models.qwen3_asr import clips
    items = []
    for name in CLIPS + (("s1200",) if long else ()):
        p = run / "audio16" / f"{name}.wav"
        x = None if p.exists() else clips.load(name).astype(np.float32)
        if x is not None:
            write_wav(p, x, SR, f32=True)
        secs = (p.stat().st_size - 44) / 4 / SR
        items.append({"id": name, "kind": "clip", "text": clips.text(name), "cls": "clip", "voice": "",
                      "seconds": round(secs, 3), **({"mac_only": True} if name == "s1200" else {})})
    for name in clips.EDGE:
        p = run / "audio16" / f"{name}.wav"
        if not p.exists():
            write_wav(p, clips.edge(name).astype(np.float32), SR, f32=True)
        items.append({"id": name, "kind": "edge", "text": "", "cls": "edge", "voice": "",
                      "seconds": round((p.stat().st_size - 44) / 4 / SR, 3)})
    return items


def variants(items: list[dict]) -> list[dict]:
    """Request variants over existing audio (fixed picks: the same every run)."""
    ctx = json.loads((ROOT / "tests" / "data" / "audio" / "qwen3_asr" / "contexts.json").read_text())
    by = {i["id"]: i for i in items}
    out = []

    def add(base, suffix, **kw):
        if base in by:
            b = by[base]
            out.append({**b, "id": f"{base}@{suffix}", "audio": b.get("audio", base), "variant": suffix, **kw})
    add("s10", "ctx_short", context=ctx["short"])
    add("s10", "ctx_long", context=ctx["long"])
    add("s10", "auto", language="auto")
    add("s2", "auto", language="auto")
    tts = [i["id"] for i in items if i["kind"] == "tts" and i["cls"] in ("sentence", "long_sentence")]
    for t in tts[:3]:
        add(t, "ctx_long", context=ctx["long"])
    for t in tts[3:7]:
        add(t, "auto", language="auto")
    return out


def main():
    argv = sys.argv[1:]
    run = run_dir(arg(argv, "--run"))
    n = int(arg(argv, "--n", 50))
    rec = arg(argv, "--recordings")
    t0 = time.time()
    old = {i["id"]: i for i in json.loads((run / "items.json").read_text())["items"]} if (run / "items.json").exists() else {}
    texts = sample_texts(n)
    have = [t for t in texts if t["id"] in old and (run / "audio16" / f"{t['id']}.wav").exists()]
    items = [old[t["id"]] for t in have]
    todo = [t for t in texts if t not in have]
    if todo:
        new = synthesize(todo, run)
        tts_audio16(new, run)
        items += new
    order = {t["id"]: k for k, t in enumerate(texts)}
    items.sort(key=lambda i: order[i["id"]])
    print(f"TTS: {len(items)} items ({len(todo)} synthesized), {sum(i['seconds'] for i in items):.0f} s of audio "
          f"({time.time() - t0:.0f} s)")
    if "--no-clips" not in argv:
        items += clip_items(run, "--long" in argv)
    if rec:
        items += recordings(Path(rec).expanduser(), run)
    items += variants(items)
    (run / "items.json").write_text(json.dumps({"items": items}, indent=1, ensure_ascii=False))
    print(f"{run}: {len(items)} items ({sum(i['kind'] == 'recording' for i in items)} recordings)")


if __name__ == "__main__":
    main()
