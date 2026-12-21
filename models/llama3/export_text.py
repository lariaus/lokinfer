"""Llama 3.x -> a lokinfer text model folder (docs/impl-notes/llama3-e2e-plan.md L2), read by src/text/pipeline.cpp
(TextModel::load): everything the generic E2E pipeline needs, nothing Llama-specific in the C++ side.

    .venv/bin/python -m models.llama3.export_text 1b|8b [OUT_DIR]

Layout (format "lokinfer-text/1"): manifest.json, tokenizer.lktok, chat_template.jinja, <graph>.<device>.skel (the .lkm
skeleton: IR + metadata incl. every target's tuned runtime options), blobs/<sha256> (one file per constant, shared by
the graphs). Graphs (GPU): "prefill" = ids i64[T] (T <= 2048), pos i64[1], kv f16[L, 2, P, W] (in place) -> f32[1, V]
logits of the last row; "decode" = the token-in / token-out step (ids i64[1] read on the GPU, certified-head argmax ->
i64[1]), same weights; "decode_b2" (1B, lokinfer-server S5.4) = the decode step of 2 conversations in one forward
(id_0, id_1, pos_0, pos_1, kv_0, kv_1 -> tok_0, tok_1).
Default OUT_DIR: ~/.cache/lokinfer/models/<model id>.
--megakernel (1b only, experimental, docs/megakernels/): the same folder with "decode" = the Llama-3.2-1B decode
megakernel (python/lokinfer/megakernels/llama3_1b.py build_decode: same contract, needs a LOKINFER_BUILD_MEGAKERNELS=ON
runtime), written to ~/.cache/lokinfer/models/<model id>-mk (never the default folder, which bench harnesses re-export).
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
MK_SUFFIX = "-mk"  # the megakernel folder: <model id>-mk
BATCH_DECODE = {"1b": (2,)}  # batched decode graphs (decode_b<N>.gpu) for lokinfer-server's concurrent slots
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


def e2e_options(gcfg: dict, gen_sha: str, rev: str, hf_id: str) -> dict:
    """The model's E2E defaults (details doc "E2E Pipeline Configurable"): generation_config.json imported once into
    the "*" section (do_sample false would mean greedy; a missing max_new_tokens never becomes an output cap), bench
    constraints, per-device context sizes with their reasons."""
    imported = {k: gcfg[k] for k in ("temperature", "top_p", "top_k", "do_sample", "eos_token_id") if k in gcfg}
    star = {}
    if gcfg.get("do_sample") is False:
        star["sampler.temperature"] = 0
    else:
        if "temperature" in gcfg:
            star["sampler.temperature"] = gcfg["temperature"]
        if "top_p" in gcfg:
            star["sampler.top_p"] = gcfg["top_p"]
        if "top_k" in gcfg:
            star["sampler.top_k"] = gcfg["top_k"]
    return {
        "_comment": "E2E defaults (docs/how-to-port-transformer-model-details.md 'E2E Pipeline Configurable'), written "
                    "by models/llama3/export_text.py.",
        "_generation_config": {"source": f"hf:{hf_id}@{rev}/generation_config.json", "sha256": gen_sha,
                               "imported": imported},
        "*": star,
        "*/bench": {"sampler.temperature": 0, "stop.ignore_eos": True},
        "*/chat": {"gen.max_output_tokens": 4096,
                   "_why_gen.max_output_tokens": "a turn must end; the context still bounds it"},
        "iphone-gpu": {"ctx.size": 8448,
                       "_why_ctx.size": "the largest dashboard scenario (8192 + 128) + margin; the 1B's KV at 8448 "
                                        "is 264 MiB (32 KiB / token): far inside the ~6.1 GB app limit"},
        "mac-gpu": {"ctx.size": 8448, "_why_ctx.size": "the largest dashboard scenario + margin (8B: 1.03 GiB of KV)"},
    }


def export(size: str, out: Path | None = None, megakernel: bool = False) -> Path:
    from huggingface_hub import hf_hub_download
    from lokinfer.text import convert_tokenizer
    from models.llama3 import model as M
    from models.llama3 import pipeline_reference as PR

    hf_id, rev = PR.MODELS[size]
    if megakernel and size != "1b":
        raise ValueError("the decode megakernel exists for the 1B only")
    out = Path(out or Path.home() / ".cache" / "lokinfer" / "models" / (MODEL_IDS[size] + (MK_SUFFIX if megakernel else "")))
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
    kvg = M.build_generate(sd, size, "gpu", variant="opt", options={"model.no_head": "1"})
    graphs["prefill_kv.gpu"] = _write_graph(kvg, "prefill_kv.gpu", out)  # non-final prefill chunks: no LM head
    del kvg
    if megakernel:
        from lokinfer import megakernels as MKS
        from lokinfer.megakernels import llama3_1b as MK1
        if not MKS.available():
            raise RuntimeError("--megakernel needs a LOKINFER_BUILD_MEGAKERNELS=ON build")
        dec = MK1.build_decode(M._consts(sd, "gpu"))
    else:
        dec = M.build_generate(sd, size, "gpu", variant="opt", token_io=True)
    graphs["decode.gpu"] = _write_graph(dec, "decode.gpu", out)
    del dec
    if size in BATCH_DECODE and not megakernel:
        # lokinfer-server (S5.4): the decode step of several conversations as one forward (src/text/pipeline.cpp
        # decodeBatch; the server batches its decoding slots)
        for nb in BATCH_DECODE[size]:
            bd = M.build_decode_batch(sd, size, nb)
            graphs[f"decode_b{nb}.gpu"] = _write_graph(bd, f"decode_b{nb}.gpu", out)
            del bd

    eos = gcfg.get("eos_token_id")
    eos = sorted(set((eos if isinstance(eos, list) else [eos]) + [128009]))  # + the template's end of turn
    manifest = {
        "format": "lokinfer-text/1",
        "model": MODEL_IDS[size],
        "variant": "f16-megakernel" if megakernel else "f16",
        "hf": {"id": hf_id, "revision": rev},
        "tokenizer": "tokenizer.lktok",
        "chat_template": "chat_template.jinja",
        "special_tokens": {"bos_token": tcfg.get("bos_token"), "eos_token": tcfg.get("eos_token")},
        "stop_ids": eos,
        "tool_format": "llama3_json",  # the server's tool-call parser (lokinfer/text/output_parser.h)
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
    (out / "e2e_options.json").write_text(json.dumps(
        e2e_options(gcfg, manifest["sha256"]["generation_config.json"], rev, hf_id), indent=1) + "\n")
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
    ap.add_argument("--megakernel", action="store_true", help="decode = the 1B decode megakernel (folder <id>-mk)")
    a = ap.parse_args()
    print(export(a.size, Path(a.out) if a.out else None, megakernel=a.megakernel))
