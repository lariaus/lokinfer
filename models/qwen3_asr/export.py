"""Qwen3-ASR -> a lokinfer speech model folder (phase 3 F3, docs/impl-notes/phase3-plan.md), read by
src/speech/speech_to_text.cpp (SpeechToText::load). Python for now; F7's C++ converter writes the same folder.

    .venv/bin/python -m models.qwen3_asr.export [OUT_DIR] [--devices gpu,cpu]

Layout: manifest.json, tokenizer.lktok, <graph>.<device>.skel (the .lkm skeleton: IR + metadata incl. every target's
tuned runtime options for that graph), blobs/<sha256> (one file per constant, shared across graphs / devices).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEFAULT_OUT = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"
PACKAGE = ROOT / "models" / "qwen3_asr" / "package"  # shipped with lokinfer (embedded in the C++ build): F7
TARGETS = ("mac-gpu", "mac-cpu", "iphone-gpu", "iphone-cpu")


def _metadata(graph: str) -> list:
    """Every target's tuned settings for `graph` (graph-scoped "<graph>:" keys resolved) as .lkm metadata."""
    import lokinfer as lk
    from lokinfer.compiler import runtime_options_metadata
    from models.qwen3_asr import model as M
    per = {t: M.graph_options(lk.runtime_options("qwen3_asr", t), graph) or {} for t in TARGETS}
    return runtime_options_metadata(per)


def _write_graph(model, graph: str, device: str, out: Path, name: str | None = None) -> dict:
    """`graph`: whose tuned runtime options go into the metadata; `name`: the skeleton's graph name (default: graph)."""
    from lokinfer import _lokinfer as C
    model._drain()
    skeleton, views = C.lkm_split(model._model, model._externals, _metadata(graph))
    skel = f"{name or graph}.{device}.skel"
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


# The prefill graph of the text pipeline is the generate graph (ids, audio rows, pos, kv): lk::text feeds the rows the
# chunk's <|audio_pad|> ids take (docs/impl-notes/qwen3-asr-e2e-plan.md "S3 design").
TEXT_GRAPH_ALIASES = {"prefill.gpu": {"graph": "generate.gpu", "inputs": ["ids", "media", "pos", "kv"]},
                      "decode.gpu": {"graph": "decode.gpu", "inputs": ["ids", "pos", "kv"]},
                      "prefill_tok.gpu": {"graph": "prefill_tok.gpu", "inputs": ["ids", "media", "pos", "kv"]}}


def text_section() -> dict:
    """The lokinfer-text/1 fields of the folder's manifest (besides format / graphs), also stored in the package so the
    C++ ModelStore writes the same manifest: chat template, stop ids, KV shape, the audio input (AudioSpec JSON of
    lk::audio, normalized by the C++ parser) and its encoder, the output post-processor."""
    from lokinfer import _lokinfer as C
    from models.qwen3_asr import model as M
    from models.qwen3_asr import reference as R
    return {
        "chat_template": "chat_template.jinja",
        "e2e_options": "e2e_options.json",  # S6 knob defaults (models/qwen3_asr/e2e_options.json, copied as is)
        "special_tokens": {"bos_token": None, "eos_token": "<|im_end|>"},
        "stop_ids": list(R.EOS),
        "vocab": M.VOCAB,
        "max_positions": 65536,  # config.json text_config.max_position_embeddings; the device's capacity is ctx_size
        "prefill_chunk": R.PREFILL_CHUNK,
        "kv": {"layers": M.LM_LAYERS, "kv_heads": M.LM_KVH, "head_dim": M.LM_HD, "dtype": "f16",
               "layout": "[layers, 2, P, kv_heads*head_dim]"},
        "inputs": {"audio": json.loads(C.audio.spec_normalize("{}")),
                   "audio_encoder": {"graph": "encoder.gpu", "placeholder_id": R.AUDIO_PAD, "rows_dim": M.LM_D}},
        "graph_aliases": TEXT_GRAPH_ALIASES,
        "post_process": "qwen3_asr",
    }


def text_manifest(base: dict, graphs: dict, text: dict) -> dict:
    """base (model, hf, tokenizer, recipe) + text fields + graphs with the aliases resolved (same skeleton / blobs)."""
    m = {**base, **{k: v for k, v in text.items() if k != "graph_aliases"}, "format": "lokinfer-text/1"}
    g = dict(graphs)
    for alias, a in text["graph_aliases"].items():
        if a["graph"] in graphs:
            g[alias] = {**graphs[a["graph"]], "inputs": a["inputs"]}
    m["graphs"] = g
    return m


def write_text_files(out: Path) -> dict:
    """chat_template.jinja (pinned HF file) and e2e_options.json into the folder and the package; returns the text
    section."""
    from huggingface_hub import hf_hub_download
    from models.qwen3_asr import reference as R
    src = Path(hf_hub_download(R.HF_ID, "chat_template.jinja", revision=R.HF_REV)).read_bytes()
    (out / "chat_template.jinja").write_bytes(src)
    PACKAGE.mkdir(parents=True, exist_ok=True)
    (PACKAGE / "chat_template.jinja").write_bytes(src)
    opts = (Path(__file__).resolve().parent / "e2e_options.json").read_bytes()
    (out / "e2e_options.json").write_bytes(opts)
    (PACKAGE / "e2e_options.json").write_bytes(opts)
    return text_section()


def update_text_only(out: Path = DEFAULT_OUT) -> Path:
    """Rewrites an exported folder's manifest + the package's text section without rebuilding any graph."""
    out = Path(out)
    man = json.loads((out / "manifest.json").read_text())
    text = write_text_files(out)
    graphs = {k: {kk: vv for kk, vv in v.items() if kk != "inputs"} for k, v in man["graphs"].items()
              if k not in TEXT_GRAPH_ALIASES or k in ("decode.gpu", "prefill_tok.gpu")}
    base = {k: man[k] for k in ("model", "hf", "tokenizer", "recipe")}
    (out / "manifest.json").write_text(json.dumps(text_manifest(base, graphs, text), indent=1))
    pkg = json.loads((PACKAGE / "package.json").read_text())
    pkg["text"] = text
    (PACKAGE / "package.json").write_text(json.dumps(pkg, indent=1))
    (out / ".complete").write_text(f"package {_sha256_file(PACKAGE / 'package.json')}\n")
    return out


def export(out: Path = DEFAULT_OUT, devices=("gpu", "cpu")) -> Path:
    from huggingface_hub import hf_hub_download
    from lokinfer.speech import convert_tokenizer
    from models.qwen3_asr import model as M
    from models.qwen3_asr import reference as R

    out = Path(out)
    (out / "blobs").mkdir(parents=True, exist_ok=True)
    (out / ".complete").unlink(missing_ok=True)  # incomplete until the end (a crash mid-export must not look done)
    convert_tokenizer(hf_hub_download(R.HF_ID, "tokenizer.json", revision=R.HF_REV), out / "tokenizer.lktok")
    sd = M.load_weights_opt()
    graphs = {}
    for dev in devices:
        enc = M.build_encoder(sd, dev, variant="opt")
        graphs[f"encoder.{dev}"] = _write_graph(enc, "encoder", dev, out)
        del enc
        gen = M.build_generate(sd, dev, variant="opt")
        graphs[f"generate.{dev}"] = _write_graph(gen, "generate", dev, out)
        del gen
        if dev == "gpu":  # the pipelined decode step (phase 3 P5): token in / token out on the GPU, same weights
            dec = M.build_generate(sd, dev, variant="opt", token_io=True)
            graphs[f"decode.{dev}"] = _write_graph(dec, "generate", dev, out, name="decode")  # tuned like generate
            del dec
            # S10 (2026-12-10): the final prefill chunk of a greedy request: token 0 from the certified fused head
            ptok = M.build_generate(sd, dev, variant="opt", tok_out=True)
            graphs[f"prefill_tok.{dev}"] = _write_graph(ptok, "generate", dev, out, name="prefill_tok")
            del ptok
    text = write_text_files(out)
    manifest = {
        "format": "lokinfer-speech/1",
        "model": "qwen3-asr-1.7b",
        "hf": {"id": R.HF_ID, "revision": R.HF_REV},
        "tokenizer": "tokenizer.lktok",
        "graphs": graphs,
        "recipe": {
            "sample_rate": R.SR, "n_mels": 128, "n_fft": 400, "hop": 160, "min_samples": 8000, "pad_frames": 100,
            "prefix": R.PREFIX, "suffix": R.SUFFIX, "audio_pad": R.AUDIO_PAD, "audio_start": M.AUDIO_START,
            "eos": list(R.EOS), "prefill_chunk": R.PREFILL_CHUNK, "lm_dim": M.LM_D, "lm_layers": M.LM_LAYERS,
            "kv_heads": M.LM_KVH, "head_dim": M.LM_HD, "max_positions": M.MAX_CAP,
            "max_new_tokens": {"base": 128, "per_second": 8},
            "context_prefix": "<|im_start|>system\n", "context_suffix": "<|im_end|>\n<|im_start|>user\n<|audio_start|>",
        },
    }
    manifest = text_manifest({k: manifest[k] for k in ("model", "hf", "tokenizer", "recipe")}, graphs, text)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if set(devices) >= {"gpu", "cpu"}:  # the shipped package needs every device's graphs: never write a partial one
        _write_package(out, graphs, sd, manifest["recipe"], text)
    # the C++ ModelStore::ensure's marker: the sha256 of the package the folder matches (a newer package rebuilds it)
    (out / ".complete").write_text(f"package {_sha256_file(PACKAGE / 'package.json')}\n")
    if set(devices) >= {"gpu", "cpu"}:  # only a full export knows every blob still referenced
        keep = {p for g in graphs.values() for p in g["constants"]}
        for p in (out / "blobs").iterdir():  # drop blobs of earlier exports nothing references any more
            if f"blobs/{p.name}" not in keep:
                p.unlink()
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def _write_package(out: Path, graphs: dict, sd: dict, recipe: dict, text: dict) -> None:
    """models/qwen3_asr/package/: what the C++ model cache (src/speech/model_store.cpp) needs to rebuild this folder from
    the HF checkpoint: the pinned source files (size + sha256), each graph's skeleton and, per constant, the folded weight
    it holds (by name; the C++ fold rules produce it) with its byte size and sha256 (checked after folding), and the one
    computed table that is not folded from the checkpoint (enc.pos)."""
    import numpy as np
    from huggingface_hub import hf_hub_download
    from models.qwen3_asr import reference as R
    names = {}
    for k, v in sd.items():
        if "w12" in k:
            continue
        a = np.ascontiguousarray(v)
        names[hashlib.sha256(memoryview(a).cast("B")).hexdigest()] = (k, a.nbytes)
    PACKAGE.mkdir(parents=True, exist_ok=True)
    pkg_graphs = {}
    for g, info in graphs.items():
        (PACKAGE / info["skeleton"]).write_bytes((out / info["skeleton"]).read_bytes())
        consts = []
        for c in info["constants"]:
            h = c.split("/", 1)[1]
            name, nbytes = names[h]  # every constant is a named folded weight (checked 2026-11-14)
            consts.append({"name": name, "bytes": nbytes, "sha256": h})
        pkg_graphs[g] = {"skeleton": info["skeleton"], "constants": consts}
    pos = np.ascontiguousarray(sd["enc.pos"], np.float16)
    (PACKAGE / "enc_pos.f16").write_bytes(pos.tobytes())
    files = {}
    for f in ("model.safetensors", "tokenizer.json"):  # (chat_template.jinja is embedded in the package itself)
        p = Path(hf_hub_download(R.HF_ID, f, revision=R.HF_REV))
        files[f] = {"size": p.stat().st_size, "sha256": _sha256_file(p)}
    pkg = {"format": "lokinfer-speech-package/1", "model": "qwen3-asr-1.7b",
           "hf": {"id": R.HF_ID, "revision": R.HF_REV, "files": files},
           "literals": {"enc.pos": {"file": "enc_pos.f16", "shape": list(pos.shape)}},
           "graphs": pkg_graphs, "recipe": recipe, "text": text}
    (PACKAGE / "package.json").write_text(json.dumps(pkg, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(DEFAULT_OUT))
    ap.add_argument("--devices", default="gpu,cpu")
    ap.add_argument("--text-only", action="store_true", help="rewrite the manifest + package text section only")
    a = ap.parse_args()
    print(update_text_only(Path(a.out)) if a.text_only else export(Path(a.out), tuple(a.devices.split(","))))
