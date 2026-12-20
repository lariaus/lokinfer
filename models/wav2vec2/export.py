"""wav2vec2-base-960h -> a lokinfer CTC model folder, read by src/speech/wav2vec2.cpp (lk::speech::Wav2Vec2Ctc::load)
and by models/wav2vec2/model.py Wav2Vec2Ctc.from_package. No Python / PyTorch / ONNX at run time.

    .venv/bin/python -m models.wav2vec2.export [OUT_DIR]

Layout (the Qwen3-ASR folder layout): manifest.json, forward.gpu.skel (the .lkm skeleton: IR + metadata incl. the tuned
runtime options), blobs/<sha256> (one file per constant), .complete (written last).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEFAULT_OUT = Path.home() / ".cache" / "lokinfer" / "models" / "wav2vec2-base-960h"
FORMAT = "lokinfer-ctc/1"
TARGETS = ("mac-gpu",)


def _write_graph(compiled, out: Path, name: str) -> dict:
    import lokinfer as lk
    from lokinfer import _lokinfer as C
    from lokinfer.compiler import runtime_options_metadata
    compiled._drain()
    meta = runtime_options_metadata({t: lk.runtime_options("wav2vec2", t) or {} for t in TARGETS})
    skeleton, views = C.lkm_split(compiled._model, compiled._externals, meta)
    skel = f"{name}.skel"
    (out / skel).write_bytes(bytes(skeleton))
    blobs = []
    for v in views:
        mv = memoryview(v)
        h = hashlib.sha256(mv).hexdigest()
        p = out / "blobs" / h
        if not p.exists() or p.stat().st_size != mv.nbytes:
            tmp = p.with_suffix(".part")
            with open(tmp, "wb") as f:
                f.write(mv)
            os.replace(tmp, p)
        blobs.append(f"blobs/{h}")
    return {"skeleton": skel, "constants": blobs}


def tokens() -> list:
    """The CTC vocabulary in id order (the checkpoint's vocab.json; id 0 = <pad> = the blank)."""
    from models.wav2vec2 import model as M
    v = json.loads((M.SNAPSHOT / "vocab.json").read_text())
    out = [t for t, _ in sorted(v.items(), key=lambda kv: kv[1])]
    assert len(out) == M.VOCAB and [v[t] for t in out] == list(range(M.VOCAB)), "vocab.json ids must be 0..V-1"
    return out


def manifest(graphs: dict) -> dict:
    from models.wav2vec2 import model as M
    return {
        "format": FORMAT,
        "model": "wav2vec2-base-960h",
        "hf": {"id": "facebook/wav2vec2-base-960h", "revision": M.SNAPSHOT.name},
        "sample_rate": 16000,
        # input contract (models/wav2vec2/model.py validate): mono f32, normalized once inside the graph
        "min_samples": M.FIELD,
        "max_samples": M.MAX_SAMPLES,
        "frames": {"field": M.FIELD, "stride": M.STRIDE},  # T = 1 + (N - field) // stride
        "vocab": tokens(),
        "blank": 0,
        "word_delimiter": "|",
        # forward.gpu: wave f32[N] -> (logits f32[T, V], log_probs f32[T, V]) on the CPU
        "graphs": graphs,
    }


def export(out: Path = DEFAULT_OUT) -> Path:
    from models.wav2vec2 import model as M
    out = Path(out)
    (out / "blobs").mkdir(parents=True, exist_ok=True)
    (out / ".complete").unlink(missing_ok=True)  # incomplete until the end
    compiled = M.build(M.fold_weights_opt(), "opt", M.runtime_options())
    graphs = {"forward.gpu": _write_graph(compiled, out, "forward.gpu")}
    (out / "manifest.json").write_text(json.dumps(manifest(graphs), indent=1))
    keep = {Path(b).name for g in graphs.values() for b in g["constants"]}
    for p in (out / "blobs").iterdir():  # blobs of an older export
        if p.name not in keep:
            p.unlink()
    (out / ".complete").write_text(FORMAT + "\n")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    out = export(Path(a.out))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
