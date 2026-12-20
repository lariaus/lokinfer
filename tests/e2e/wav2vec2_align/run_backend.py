"""Step 2: one backend's emissions + alignments for every item of a run.

    .venv/bin/python tests/e2e/wav2vec2_align/run_backend.py python|python_b|mac_gpu --run NAME

Every backend reads the same <run>/audio16/<id>.wav, splits each pass into <= 30 s calls the app's way (common.chunks),
concatenates the calls' log-probs and runs the same aligner (common.align). Writes <run>/emissions/<backend>/<id>.npy
(f32 [frames, 32]) and <run>/results/<backend>.json (per item: frames, calls, words). Timings are informational.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np  # noqa: E402

from common import BACKENDS, ROOT, SR, align, arg, chunks, load_items, read_wav16, run_dir  # noqa: E402

CHECKPOINT = "facebook/wav2vec2-base-960h"
CLI = os.path.join(os.environ.get("LOKINFER_BUILD_DIR", str(ROOT / "build")), "lokinfer-wav2vec2")


def torch_emitter(device: str, half: bool = False):
    """The app's emission script: processor normalization + Wav2Vec2ForCTC f32 + log_softmax, one waveform per call
    (half: the same model in fp16, PyTorch's own half-precision run: the legitimate numeric envelope)."""
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    proc = Wav2Vec2Processor.from_pretrained(CHECKPOINT, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(CHECKPOINT, local_files_only=True).eval().to(device)
    dtype = torch.float16 if half else torch.float32
    model = model.to(dtype)

    @torch.inference_mode()
    def emit(x: np.ndarray) -> np.ndarray:
        inputs = proc(x, sampling_rate=SR, return_tensors="pt")
        logits = model(inputs.input_values.to(device, dtype)).logits[0].float()
        return torch.log_softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
    return emit


def mac_gpu(run, items) -> dict:
    """All calls of all items in ONE lokinfer-wav2vec2 process (one model load): a manifest of 30 s windows."""
    calls = [(it, b, e) for it in items for b, e in chunks(it["samples"], it["text"])]
    out = {}
    with tempfile.TemporaryDirectory() as d:
        man = os.path.join(d, "manifest.txt")
        with open(man, "w") as f:
            for it, b, e in calls:
                f.write(f"{run / 'audio16' / (it['id'] + '.wav')} {b / SR:.9f} {e / SR:.9f}\n")
        t0 = time.perf_counter()
        r = subprocess.run([CLI, "--manifest", man, "--out", d], capture_output=True, text=True)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            raise SystemExit(f"lokinfer-wav2vec2 failed:\n{r.stderr}\n{r.stdout[-2000:]}")
        lines = [json.loads(s) for s in r.stdout.splitlines()]
        assert len(lines) == len(calls)
        for (it, b, e), line in zip(calls, lines):
            assert line["samples"] == e - b, (it["id"], line)
            out.setdefault(it["id"], []).append((np.load(line["logprobs"]), line["ms"]))
    print(f"  one process, {len(calls)} calls, {wall:.1f} s wall; {r.stderr.strip().splitlines()[-1]}", flush=True)
    return out


def main():
    backend = sys.argv[1]
    assert backend in BACKENDS, f"backend: one of {list(BACKENDS)}"
    run = run_dir(arg(sys.argv, "--run"))
    items = load_items(run)
    (run / "emissions" / backend).mkdir(parents=True, exist_ok=True)
    if backend == "mac_gpu":
        per = mac_gpu(run, items)
    else:
        emit = torch_emitter("mps", half=backend == "python_b")
        per = {}
        for it in items:
            x = read_wav16(run / "audio16" / f"{it['id']}.wav")
            for b, e in chunks(it["samples"], it["text"]):
                t0 = time.perf_counter()
                lp = emit(x[b:e])
                per.setdefault(it["id"], []).append((lp, (time.perf_counter() - t0) * 1000))
    results = {"backend": backend, "label": BACKENDS[backend], "items": {}}
    for it in items:
        parts = per.get(it["id"], [])
        em = np.concatenate([p for p, _ in parts]) if parts else np.zeros((0, 32), np.float32)
        assert np.isfinite(em).all(), it["id"]
        np.save(run / "emissions" / backend / f"{it['id']}.npy", em)
        words = align(it["text"], em, it["samples"])
        results["items"][it["id"]] = {"frames": int(em.shape[0]), "calls": len(parts),
                                      "ms": round(sum(m for _, m in parts), 2), "words": words}
    (run / "results").mkdir(exist_ok=True)
    (run / "results" / f"{backend}.json").write_text(json.dumps(results))
    n = sum(len(v["words"]) for v in results["items"].values())
    a = sum(w["start_ms"] is not None for v in results["items"].values() for w in v["words"])
    print(f"{backend}: {len(items)} items, {a} / {n} words aligned -> {run / 'results' / (backend + '.json')}")


if __name__ == "__main__":
    main()
