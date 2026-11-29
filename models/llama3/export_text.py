"""Llama 3.x -> a lokinfer text model folder (docs/impl-notes/llama3-e2e-plan.md L2), read by src/text/pipeline.cpp
(TextModel::load): everything the generic E2E pipeline needs, nothing Llama-specific in the C++ side.

    .venv/bin/python -m models.llama3.export_text 1b|8b [OUT_DIR]

Layout (format "lokinfer-text/1"): manifest.json, tokenizer.lktok, chat_template.jinja, <graph>.<device>.skel (the .lkm
skeleton: IR + metadata incl. every target's tuned runtime options), blobs/<sha256> (one file per constant, shared by
the graphs). Graphs (GPU): "prefill" = ids i64[T] (T <= 2048), pos i64[1], kv f16[L, 2, P, W] (in place) -> f32[1, V]
logits of the last row; "decode" = the token-in / token-out step (ids i64[1] read on the GPU, certified-head argmax ->
i64[1]), same weights.
Default OUT_DIR: ~/.cache/lokinfer/models/<model id>.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL_IDS = {"1b": "llama-3.2-1b-instruct", "8b": "llama-3.1-8b-instruct"}
TARGETS = ("mac-gpu", "mac-cpu", "iphone-gpu", "iphone-cpu")


def _metadata() -> list:
    import lokinfer as lk
    from lokinfer.compiler import runtime_options_metadata
    return runtime_options_metadata({t: lk.runtime_options("llama3", t) or {} for t in TARGETS})


def _write_graph(model, name: str, out: Path) -> dict:
    from lokinfer import _lokinfer as C
    model._drain()
    skeleton, views = C.lkm_split(model._model, model._externals, _metadata())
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


def export(size: str, out: Path | None = None) -> Path:
    from huggingface_hub import hf_hub_download
    from lokinfer.text import convert_tokenizer
    from models.llama3 import model as M
    from models.llama3 import pipeline_reference as PR

    hf_id, rev = PR.MODELS[size]
    out = Path(out or Path.home() / ".cache" / "lokinfer" / "models" / MODEL_IDS[size])
    (out / "blobs").mkdir(parents=True, exist_ok=True)
    (out / ".complete").unlink(missing_ok=True)  # incomplete until the end
    files = {n: hf_hub_download(hf_id, n, revision=rev) for n in
             ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "config.json")}
    convert_tokenizer(files["tokenizer.json"], out / "tokenizer.lktok")
    tcfg = json.loads(Path(files["tokenizer_config.json"]).read_text())
    (out / "chat_template.jinja").write_text(tcfg["chat_template"])
    gcfg = json.loads(Path(files["generation_config.json"]).read_text())
    cfg = M.CONFIGS[size]

    sd = M.load_weights(size)
    graphs = {}
    gen = M.build_generate(sd, size, "gpu", variant="opt")
    graphs["prefill.gpu"] = _write_graph(gen, "prefill.gpu", out)
    del gen
    dec = M.build_generate(sd, size, "gpu", variant="opt", token_io=True)
    graphs["decode.gpu"] = _write_graph(dec, "decode.gpu", out)
    del dec

    eos = gcfg.get("eos_token_id")
    eos = sorted(set((eos if isinstance(eos, list) else [eos]) + [128009]))  # + the template's end of turn
    manifest = {
        "format": "lokinfer-text/1",
        "model": MODEL_IDS[size],
        "variant": "f16",
        "hf": {"id": hf_id, "revision": rev},
        "tokenizer": "tokenizer.lktok",
        "chat_template": "chat_template.jinja",
        "special_tokens": {"bos_token": tcfg.get("bos_token"), "eos_token": tcfg.get("eos_token")},
        "stop_ids": eos,
        "sampling_defaults": {k: gcfg[k] for k in ("temperature", "top_p", "top_k", "do_sample") if k in gcfg},
        "graphs": graphs,
        "kv": {"layers": cfg.layers, "kv_heads": cfg.kv_heads, "head_dim": cfg.head_dim, "dtype": "f16",
               "layout": "[layers, 2, P, kv_heads*head_dim]"},
        "vocab": cfg.vocab,
        "max_positions": 131072,
        "prefill_chunk": M.PREFILL_CHUNK,
        "sha256": {n: PR.sha256(p) for n, p in files.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    keep = {p for g in graphs.values() for p in g["constants"]}
    for p in (out / "blobs").iterdir():
        if f"blobs/{p.name}" not in keep:
            p.unlink()
    (out / ".complete").write_text("ok\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("size", choices=sorted(MODEL_IDS))
    ap.add_argument("out", nargs="?")
    a = ap.parse_args()
    print(export(a.size, Path(a.out) if a.out else None))
