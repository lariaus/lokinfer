"""Phase 3 F9: warm end-to-end speech-to-text, lokinfer vs the baselines (docs/impl-notes/phase3-plan.md "F9").

Timed span (the Open ASR Leaderboard's): float32 PCM in memory -> text, in a process with the model loaded:
features + encoder + prefill + greedy decode + detokenize + output parsing (English, greedy,
max_new_tokens = 128 + 8 s, transcription_only). Each engine runs in its own process (one model in memory at a time);
2 warm-up calls on s2 first, then per case: 8 s idle, 1 warm-up, N timed calls, median (+ min, first call). The text of
every call is compared with the reference's (transformers on MPS, the path english-practice runs today).

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock scripts/lk-lock /tmp/lokinfer-macbench.lock \\
        .venv/bin/python bench/speech/bench_e2e.py [--impl lokinfer "transformers MPS" mlx-audio ...] [--cases s2 s30 ...]
Engines: lokinfer (SpeechToText, Mac GPU), "transformers MPS" (f16), "transformers CPU" (f16, short clips only),
mlx-audio (Python, f16 model, its own front end; separate venv: lokinfer.local.json mlx_python).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"
CASES = ["s2", "s5", "s10", "s30", "s60", "s111", "s300", "s1200"]
COOL_S = float(os.environ.get("LOKINFER_BENCH_COOL_S", "8"))


def runs_for(seconds: float) -> int:
    return 7 if seconds <= 30 else 5 if seconds <= 120 else 3 if seconds <= 300 else 1


# ---- workers (one engine per process) ------------------------------------------------------------------------------

def _lokinfer_engine(device: str = "gpu"):
    from lokinfer import _lokinfer as C
    stt = C.speech.SpeechToText.load(str(MODEL), device)
    return lambda x: stt.transcribe(x).text


def _transformers_engine(device: str):
    import torch
    from models.qwen3_asr import reference as R
    proc = R.processor()
    model = R.load_model(dtype=torch.float16, device=device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)

    def run(x):
        inp = proc.apply_transcription_request(audio=x, language="English").to(device)
        inp["input_features"] = inp["input_features"].to(torch.float16)
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=int(128 + 8 * len(x) / 16000), do_sample=False)
        sync()
        return proc.decode(out[:, inp["input_ids"].shape[1]:], return_format="transcription_only")[0]
    return run


def worker(impl: str, clip_dir: str, cases: list[str]):
    eng = {"lokinfer": _lokinfer_engine, "lokinfer CPU": lambda: _lokinfer_engine("cpu"), "transformers MPS": lambda: _transformers_engine("mps"),
           "transformers CPU": lambda: _transformers_engine("cpu")}[impl]()
    audio = {c: np.load(Path(clip_dir) / f"{c}.npy") for c in ["s2"] + cases}
    for _ in range(2):
        eng(audio["s2"])
    for c in cases:
        x = audio[c]
        time.sleep(COOL_S)
        t = time.perf_counter()
        text = eng(x)
        first = (time.perf_counter() - t) * 1e3
        ts = []
        for _ in range(runs_for(len(x) / 16000)):
            t = time.perf_counter()
            text = eng(x)
            ts.append((time.perf_counter() - t) * 1e3)
        print("RESULT " + json.dumps({"impl": impl, "case": c, "seconds": len(x) / 16000, "median_ms": float(np.median(ts)),
                                      "min_ms": float(np.min(ts)), "warmup_ms": first, "n": len(ts), "text": text}), flush=True)


# ---- orchestration ------------------------------------------------------------------------------------------------------

MLX_WORKER = ROOT / "bench" / "speech" / "runners" / "mlx_audio_e2e.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", nargs="+", default=["lokinfer", "transformers MPS", "mlx-audio"])
    ap.add_argument("--cases", nargs="+", default=CASES)
    ap.add_argument("--worker", default=None)
    ap.add_argument("--clip-dir", default=None)
    ap.add_argument("--out", default=str(Path.home() / ".cache" / "lokinfer" / "qwen3asr" / "bench" / "stt_e2e.jsonl"))
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker, a.clip_dir, a.cases)
    from lokinfer import localconfig
    from models.qwen3_asr import clips
    results = []
    with tempfile.TemporaryDirectory() as d:
        for c in sorted(set(["s2"] + a.cases)):
            np.save(Path(d) / f"{c}.npy", np.ascontiguousarray(clips.load(c), dtype=np.float32))
        for impl in a.impl:
            cases = [c for c in a.cases if "CPU" not in impl or c in ("s2", "s5", "s10")]
            if impl == "mlx-audio":
                py = localconfig.get("mlx_python")
                mdir = Path(localconfig.get("baselines_dir") or "") / "models" / "qwen3-asr-mlx-f16"
                cmd = [py, str(MLX_WORKER), str(mdir), d, *cases]
            else:
                cmd = [sys.executable, __file__, "--worker", impl, "--clip-dir", d, "--cases", *cases]
            print(f"== {impl}: {' '.join(cases)}", flush=True)
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True)
            for line in p.stdout:
                if line.startswith("RESULT "):
                    r = json.loads(line[7:])
                    r["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                    results.append(r)
                    print(f"  {r['case']:6s} {r['median_ms']:10.1f} ms (min {r['min_ms']:.1f}, first {r['warmup_ms']:.1f})", flush=True)
                    with open(a.out, "a") as f:
                        f.write(json.dumps(r) + "\n")
            p.wait()
    ref = {r["case"]: r["text"] for r in results if r["impl"] == "transformers MPS"}
    print("\ncase    " + "".join(f"{i:>20s}" for i in a.impl))
    for c in a.cases:
        row = {r["impl"]: r for r in results if r["case"] == c}
        cells = []
        for i in a.impl:
            r = row.get(i)
            mark = "" if not r or c not in ref else (" =" if r["text"] == ref[c] else " !")
            cells.append(f"{r['median_ms']:17.1f}{mark:>3s}" if r else f"{'-':>20s}")
        print(f"{c:7s} " + "".join(cells))
    print("(= text equals the transformers MPS reference, ! differs)")


if __name__ == "__main__":
    main()
