"""CPU component benches of the speech-to-text pipeline (Qwen3-ASR E2E plan S7): log-mel front end, resampler,
streaming detokenizer, lokinfer vs the reference libraries. Method + sources: docs/impl-notes/research-asr-e2e/
s7-components.md.

    PYTHONPATH=. .venv/bin/python -m bench.components.asr_frontend [--only mel,resample,detok] [--threads 1]
        [--out perf/asr-components.json]

Protocol (same for every row):
- inputs: the E2E audio scenarios' PCM (clip-2s / 30s / 5min / 20min, 16 kHz f32, bench/e2e/scenarios.py); the
  resampler's 44.1 / 48 kHz inputs are made from them once with soxr VHQ (untimed); detokenizer ids = the reference
  transcripts' ids (clip-5min / 20min) and a 32k-token tiling of them;
- single thread by default (OMP / VECLIB / OPENBLAS / MKL = 1, torch.set_num_threads(1)); --threads N for P-core rows;
- warm-up: one call, then calls until >= 0.5 s; timed: >= 30 calls or >= 2 s (at least 3 calls for long inputs, cap
  10 s); median reported;
- accuracy before speed: every row's output is checked (mel: max |diff| vs HF WhisperFeatureExtractor's numpy path,
  limit 1e-3 after normalization; resampler: max |diff| vs torchaudio sinc_interp_kaiser with librosa's kaiser_best
  parameters = our recipe, other recipes are a different quality tier and only report their diff; detokenizer: the
  concatenated pieces == decode(all ids) byte for byte). A row that fails its check is listed as rejected, never timed.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path


def _threads(n: int) -> None:
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMBA_NUM_THREADS"):
        os.environ[k] = str(n)


if __name__ == "__main__":  # thread env before numpy / torch load their BLAS
    _t = sys.argv[sys.argv.index("--threads") + 1] if "--threads" in sys.argv else "1"
    _threads(int(_t))

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = "qwen3-asr-1.7b"
CLIPS = ["clip-2s", "clip-30s", "clip-5min", "clip-20min"]


THREADS = 1  # --threads: cores the lokinfer mel may use (same as the references' thread env)
CHECK_ONLY = False  # --check: outputs + equality checks only, no timing (smoke runs while a GPU record runs)


def timeit(fn, min_calls=30, min_s=2.0, cap_s=10.0, warm_s=0.5) -> dict:
    if CHECK_ONLY:
        return {}
    fn()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warm_s:
        fn()
    ts = []
    t0 = time.perf_counter()
    while True:
        a = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - a) * 1e3)
        el = time.perf_counter() - t0
        if (len(ts) >= min_calls and el >= min_s) or (len(ts) >= min(3, min_calls) and el >= cap_s):
            break
    return {"median_ms": round(statistics.median(ts), 4), "min_ms": round(min(ts), 4), "calls": len(ts)}


def clips() -> dict[str, np.ndarray]:
    from bench.e2e import scenarios as S
    out = {}
    for s in S.load(MODEL):
        if s["id"] in CLIPS:
            out[s["id"]] = np.fromfile(S.audio_file(MODEL, s), dtype=np.float32)
    return {k: out[k] for k in CLIPS if k in out}


# ---- log-mel -----------------------------------------------------------------------------------------------------------


def bench_mel(audio: dict, rows: list):
    from lokinfer import _lokinfer as C
    from transformers import WhisperFeatureExtractor
    import librosa
    import torch
    import torchaudio

    fe = WhisperFeatureExtractor(feature_size=128)
    fb_t = torch.from_numpy(fe.mel_filters.T.astype(np.float32))  # HF's slaney filters [128, 201]

    def norm(m):  # Whisper normalization on a [128, F] log10 mel (per clip)
        m = np.maximum(m, m.max() - 8.0)
        return (m + 4.0) / 4.0

    def lokinfer_mel(x):
        F, a = C.audio.log_mel(x, threads=THREADS)  # the pipeline's spec: [chunks, 128, 100] chunks; --threads cores
        return np.concatenate(list(a), axis=1)[:, :F]

    def lokinfer_stream_mel(x):  # StreamingLogMel: 100 ms pushes, features every 2 s (the live update cadence)
        F, a = C.audio.log_mel_stream_run(x, 1600, 32000)
        return np.concatenate(list(a), axis=1)[:, :F]

    def hf_numpy(x):
        return fe._np_extract_fbank_features(x[None], "cpu")[0]

    def hf_torch(x):
        return fe._torch_extract_fbank_features(x[None], "cpu")[0]

    def librosa_mel(x):
        S = np.abs(librosa.stft(x, n_fft=400, hop_length=160, window="hann", center=True, pad_mode="reflect")) ** 2
        m = np.log10(np.maximum(fe.mel_filters.T @ S[:, :-1], 1e-10))
        return norm(m)

    win = torch.hann_window(400)

    def torch_mel(x):
        st = torch.stft(torch.from_numpy(x), 400, 160, window=win, center=True, pad_mode="reflect",
                        return_complex=True)
        m = torch.log10(torch.clamp(fb_t @ (st[:, :-1].abs() ** 2), min=1e-10)).numpy()
        return norm(m)

    tam = torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=128, power=2.0,
                                               mel_scale="slaney", norm="slaney", center=True, pad_mode="reflect")

    def torchaudio_mel(x):
        m = torch.log10(torch.clamp(tam(torch.from_numpy(x))[:, :-1], min=1e-10)).numpy()
        return norm(m)

    import kaldi_native_fbank as knf

    def knf_mel(x):  # OnlineWhisperFbank returns the linear mel power; its framing / filters differ (median 0.05)
        o = knf.WhisperFeatureOptions()
        o.dim = 128
        f = knf.OnlineWhisperFbank(o)
        f.accept_waveform(16000, x)
        f.input_finished()
        m = np.stack([f.get_frame(i) for i in range(f.num_frames_ready)]).T
        return norm(np.log10(np.maximum(m, 1e-10)))

    impls = {"lokinfer": lokinfer_mel, "lokinfer-stream-100ms": lokinfer_stream_mel, "hf-numpy": hf_numpy, "hf-torch": hf_torch, "librosa": librosa_mel,
             "torch.stft": torch_mel, "torchaudio": torchaudio_mel, "kaldi-native-fbank": knf_mel}
    other = {"kaldi-native-fbank"}  # a different recipe: speed reference only
    for clip, x in audio.items():
        ref = hf_numpy(x)
        for name, fn in impls.items():
            out = fn(x)
            n = min(out.shape[1], ref.shape[1])
            diff = float(np.max(np.abs(out[:, :n] - ref[:, :n]))) if out.shape[0] == ref.shape[0] else None
            row = {"component": "log-mel", "case": clip, "impl": name, "seconds": round(len(x) / 16000, 2),
                   "max_abs_diff_vs_hf_numpy": diff,
                   "tier": "other recipe (speed reference only)" if name in other else "whisper"}
            if name not in other and (diff is None or diff > 1e-3 or out.shape != ref.shape):
                row["rejected"] = f"output differs (shape {out.shape} vs {ref.shape}, max diff {diff})"
            else:
                row.update(timeit(lambda: fn(x)))
            rows.append(row)
            print(json.dumps(row), flush=True)


# ---- resampler ----------------------------------------------------------------------------------------------------------


def bench_resample(audio: dict, rows: list):
    from lokinfer import _lokinfer as C
    import resampy
    import samplerate
    import soxr
    import torch
    import torchaudio.functional as AF
    import torchaudio.transforms as AT

    kb = dict(lowpass_filter_width=64, rolloff=0.9475937167399596, resampling_method="sinc_interp_kaiser",
              beta=14.769656459379492)  # librosa kaiser_best == our recipe (the english-practice reference's path)
    for rate in (48000, 44100):
        for clip, x16 in audio.items():
            x = soxr.resample(x16, 16000, rate, "VHQ").astype(np.float32)  # untimed input
            ref = AF.resample(torch.from_numpy(x), rate, 16000, **kb).numpy()
            tr = AT.Resample(rate, 16000, **kb)
            pushes = [rate // 100] * (len(x) // (rate // 100))  # 10 ms microphone pushes
            impls = {
                "lokinfer": lambda: C.speech.resample(x, rate, 16000),  # all cores: 16k-output blocks (dispatch_apply)
                "lokinfer-1-thread": lambda: C.audio.resample_stream(x, rate, 16000, [len(x)]),  # one push, one core
                "lokinfer-stream-10ms": lambda: C.audio.resample_stream(x, rate, 16000, pushes),
                "torchaudio.functional": lambda: AF.resample(torch.from_numpy(x), rate, 16000, **kb).numpy(),
                "torchaudio.Resample": lambda: tr(torch.from_numpy(x)).numpy(),
                "resampy-kaiser_best": lambda: resampy.resample(x, rate, 16000, filter="kaiser_best"),
                "soxr-HQ": lambda: soxr.resample(x, rate, 16000, "HQ"),
                "soxr-VHQ": lambda: soxr.resample(x, rate, 16000, "VHQ"),
                "libsamplerate-sinc_best": lambda: samplerate.resample(x, 16000 / rate, "sinc_best"),
            }
            same_tier = {"lokinfer", "lokinfer-1-thread", "lokinfer-stream-10ms", "torchaudio.functional", "torchaudio.Resample"}
            for name, fn in impls.items():
                if clip == "clip-20min" and not name.startswith("lokinfer"):
                    # references on 20 min: up to ~130 s per call single-thread and linear in length (the clip-5min rows
                    # give their rate): not run (2026-12-09: running them made the component run > 1 h)
                    continue
                out = np.asarray(fn(), dtype=np.float32)
                n = min(len(out), len(ref))
                diff = float(np.max(np.abs(out[:n] - ref[:n]))) if n else None
                row = {"component": "resample", "case": f"{clip}@{rate}", "impl": name, "seconds": round(len(x16) / 16000, 2),
                       "out_len": len(out), "ref_len": len(ref), "max_abs_diff_vs_kaiser_best": diff,
                       "tier": "kaiser_best" if name in same_tier else "other recipe (speed reference only)"}
                # length: librosa's exact rule ceil(n * 16000 / rate) in float64; torchaudio computes it in float32
                # (torch.as_tensor(new * len / orig)) and can be one short (clip-5min@44100: 4802537 vs 4802538)
                want = int(np.ceil(len(x) * 16000 / rate))
                row["want_len"] = want
                if name in same_tier and (diff is None or diff > 1e-4 or len(out) not in (want, len(ref))):
                    row["rejected"] = f"differs from kaiser_best (len {len(out)} vs {len(ref)}, max diff {diff})"
                else:
                    row.update(timeit(fn))
                rows.append(row)
                print(json.dumps(row), flush=True)


# ---- streaming detokenizer -------------------------------------------------------------------------------------------------


def bench_detok(rows: list):
    from lokinfer import _lokinfer as C
    from tokenizers.decoders import DecodeStream

    from bench.e2e import scenarios as S
    sc = {s["id"]: s for s in S.load(MODEL)}
    ours = C.text.Tokenizer.load(str(Path.home() / ".cache" / "lokinfer" / "models" / MODEL / "tokenizer.lktok"))
    from transformers import AutoTokenizer  # the checkpoint ships vocab.json + merges.txt: its fast (Rust) tokenizer
    hf = AutoTokenizer.from_pretrained("Qwen/Qwen3-ASR-1.7B").backend_tokenizer
    eos = {151643, 151645}
    base = [i for i in sc["clip-20min"]["ref_output_ids"] if i not in eos]
    cases = {"clip-5min": [i for i in sc["clip-5min"]["ref_output_ids"] if i not in eos], "clip-20min": base,
             "32k": (base * (32768 // len(base) + 1))[:32768]}
    # multi-byte text (CJK, emoji, accents): tokens that end mid UTF-8 character exercise the hold-back path
    mixed = "语音识别测试，今天天气很好。🎙️👍 Café naïve façade — ¿qué tal? 日本語のテキスト。한국어 문장입니다. "
    cases["mixed-utf8"] = (hf.encode(mixed, add_special_tokens=False).ids * 40)[:4096]

    def hf_stream(ids):
        ds = DecodeStream(skip_special_tokens=True)
        out = []
        for i in ids:
            p = ds.step(hf, i)
            if p:
                out.append(p)
        return "".join(out)

    def naive(ids):  # TextStreamer-style: re-decode everything each step, emit the new suffix
        out, prev = [], ""
        for k in range(1, len(ids) + 1):
            t = hf.decode(ids[:k], skip_special_tokens=True)
            if not t.endswith("�"):
                out.append(t[len(prev):])
                prev = t
        return "".join(out) + hf.decode(ids, skip_special_tokens=True)[len(prev):]

    impls = {"lokinfer StreamDecoder": lambda ids: "".join(ours.decode_stream(ids)),
             "tokenizers DecodeStream": hf_stream, "naive re-decode (TextStreamer)": naive}
    for case, ids in cases.items():
        ref = hf.decode(ids, skip_special_tokens=True)
        for name, fn in impls.items():
            if name.startswith("naive") and len(ids) > 5000:
                continue  # quadratic: minutes per call at 32k
            out = fn(ids)
            row = {"component": "detokenizer", "case": case, "impl": name, "tokens": len(ids)}
            if out != ref:
                k = next((j for j, (a, b) in enumerate(zip(out, ref)) if a != b), min(len(out), len(ref)))
                row["rejected"] = f"text differs from decode(all) at char {k}"
            else:
                row.update(timeit(lambda: fn(ids), min_calls=10, min_s=1.0, cap_s=20.0))
                if "median_ms" in row:
                    row["us_per_token"] = round(row["median_ms"] * 1e3 / len(ids), 3)
            rows.append(row)
            print(json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="mel,resample,detok")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="perf/asr-components.json")
    ap.add_argument("--clips", default=",".join(CLIPS))
    ap.add_argument("--check", action="store_true", help="equality checks only, nothing timed or written")
    a = ap.parse_args()
    global CHECK_ONLY
    CHECK_ONLY = a.check
    import torch
    torch.set_num_threads(a.threads)
    global THREADS
    THREADS = a.threads
    audio, rows = {k: v for k, v in clips().items() if k in a.clips.split(",")}, []
    only = a.only.split(",")
    if "mel" in only:
        bench_mel(audio, rows)
    if "resample" in only:
        bench_resample(audio, rows)
    if "detok" in only:
        bench_detok(rows)
    if a.check:
        bad = [r for r in rows if "rejected" in r]
        print(f"check: {len(rows)} rows, {len(bad)} rejected")
        for r in bad:
            print(f"  REJECTED {r['component']} {r['case']} {r['impl']}: {r['rejected']}")
        return
    import numpy, librosa, soxr, tokenizers, torchaudio, transformers  # noqa: E401
    meta = {"threads": a.threads, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "versions": {"numpy": numpy.__version__, "torch": torch.__version__, "torchaudio": torchaudio.__version__,
                         "transformers": transformers.__version__, "librosa": librosa.__version__,
                         "soxr": soxr.__version__, "tokenizers": tokenizers.__version__}}
    out = ROOT / a.out
    old = json.loads(out.read_text()) if out.exists() else {"schema": "lokinfer.asr-components/1", "runs": []}
    # replace only the re-measured components of the same thread count; other components keep their run
    comp = {"mel": "log-mel", "resample": "resample", "detok": "detokenizer"}
    redone = {comp[o] for o in only}
    kept = []
    for r in old["runs"]:
        if r["meta"]["threads"] == a.threads:
            r["rows"] = [x for x in r["rows"] if x["component"] not in redone]
            r["meta"]["only"] = [o for o in r["meta"].get("only", []) if comp[o] not in redone]
            if not r["rows"]:
                continue
        kept.append(r)
    old["runs"] = kept + [{"meta": {**meta, "only": only}, "rows": rows}]
    out.write_text(json.dumps(old, indent=1) + "\n")
    print(f"wrote {out.relative_to(ROOT)} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
