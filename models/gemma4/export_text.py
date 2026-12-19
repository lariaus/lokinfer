"""Gemma 4 31B -> a lokinfer text model folder (docs/impl-notes/gemma4-31b-e2e-plan.md G31E.4), read by
src/text/pipeline.cpp (TextModel::load). Nothing Gemma-specific on the C++ side: the manifest carries it.

    .venv/bin/python -m models.gemma4.export_text [OUT_DIR]

Layout ("lokinfer-text/1", as models/llama3/export_text.py) with two differences:
  * kv_groups: [sliding: 50 layers x 4096 wide, a ring of 2048 rows, window 1024; global: 10 layers x 2048, linear];
    the graphs take (ids, pos, kv_sliding, kv_global);
  * zero-copy weights: a constant that lies inside one of the fold's memory-mapped .npy files is recorded as
    {"file": <absolute path>, "offset", "size"} (the pipeline maps the fold's own file: no second copy on disk or in
    memory); only the small rest (tables built in memory) becomes blobs/<sha256>. Re-export after a re-fold (the
    offsets point into those files; the manifest records the fold version).
Graphs (GPU, opt variant, mac-gpu runtime options baked in): prefill (ids i64[T] -> f32[1, V] soft-capped logits of the
last row), prefill_kv (non-final chunks: no head), decode (token in / token out: i64[1] read on the GPU -> argmax).
Default OUT_DIR: ~/.cache/lokinfer/models/gemma-4-31b-it-qat-q4_0.
"""
import argparse
import bisect
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL_ID = "gemma-4-31b-it-qat-q4_0"
TARGETS = ("mac-gpu", "mac-cpu", "iphone-gpu", "iphone-cpu")
REASONING = {"open": "<|channel>", "close": "<channel|>", "label": "thought\n"}


def _metadata() -> list:
    import lokinfer as lk
    from lokinfer.compiler import runtime_options_metadata
    return runtime_options_metadata({t: lk.runtime_options("gemma4", t) or {} for t in TARGETS})


def _root_memmap(a):
    """The memory-mapped array at the root of a's view chain (np.load(mmap_mode="r")), or None. Not the first memmap on
    the chain: a slice of a memmap is a memmap too and inherits its parent's filename and offset."""
    root = None
    b = a
    while isinstance(b, np.ndarray):
        if isinstance(b, np.memmap) and getattr(b, "filename", None):
            root = b
        b = b.base
    return root


class FileRanges:
    """Address ranges of the fold's memory-mapped arrays -> (file, offset)."""

    def __init__(self, sd: dict):
        self.ranges = {}
        for a in sd.values():
            r = _root_memmap(a) if isinstance(a, np.ndarray) else None
            if r is not None:
                base = r.__array_interface__["data"][0]
                self.ranges[base] = (base + r.nbytes, r.filename, r.offset)
        self.starts = sorted(self.ranges)

    def find(self, ptr: int, n: int):
        i = bisect.bisect_right(self.starts, ptr) - 1
        if i < 0:
            return None
        base = self.starts[i]
        end, path, off = self.ranges[base]
        if ptr + n > end:
            return None
        return {"file": str(Path(path).resolve()), "offset": off + (ptr - base), "size": n}


def _write_graph(model, name: str, out: Path, files: FileRanges, stats: dict) -> dict:
    from lokinfer import _lokinfer as C
    model._drain()
    skeleton, views = C.lkm_split(model._model, model._externals, _metadata())
    skel = f"{name}.skel"
    (out / skel).write_bytes(bytes(skeleton))
    consts = []
    for v in views:
        mv = memoryview(v)
        ref = files.find(v.__array_interface__["data"][0], mv.nbytes) if mv.nbytes else None
        if ref is not None:
            consts.append(ref)
            stats["mapped"] += mv.nbytes
            continue
        h = hashlib.sha256(mv).hexdigest()
        p = out / "blobs" / h
        if not p.exists() or p.stat().st_size != mv.nbytes:
            tmp = p.with_suffix(".part")
            with open(tmp, "wb") as f:
                f.write(mv)
            os.replace(tmp, p)
        consts.append(f"blobs/{h}")
        stats["blobs"] += mv.nbytes
    return {"skeleton": skel, "constants": consts}


def e2e_options(gcfg: dict, gen_sha: str, rev: str, hf_id: str) -> dict:
    """E2E defaults (details doc "E2E Pipeline Configurable"): generation_config.json's sampling in "*", bench
    constraints, the Mac context size with its reason."""
    imported = {k: gcfg[k] for k in ("temperature", "top_p", "top_k", "do_sample", "eos_token_id") if k in gcfg}
    star = {}
    if gcfg.get("do_sample") is False:
        star["sampler.temperature"] = 0
    else:
        for k, knob in (("temperature", "sampler.temperature"), ("top_p", "sampler.top_p"), ("top_k", "sampler.top_k")):
            if k in gcfg:
                star[knob] = gcfg[k]
    return {
        "_comment": "E2E defaults (docs/how-to-port-transformer-model-details.md 'E2E Pipeline Configurable'), written "
                    "by models/gemma4/export_text.py.",
        "_generation_config": {"source": f"hf:{hf_id}@{rev}/generation_config.json", "sha256": gen_sha,
                               "imported": imported},
        "*": star,
        "*/bench": {"sampler.temperature": 0, "stop.ignore_eos": True, "template.thinking": "off"},
        "*/chat": {"gen.max_output_tokens": 4096,
                   "_why_gen.max_output_tokens": "a turn must end; the context still bounds it"},
        "mac-gpu": {"ctx.size": 8448,
                    "_why_ctx.size": "the largest dashboard scenario (8192 + 128) + margin: 10 global layers x 80 KiB "
                                     "/ token = 660 MiB, + the sliding ring (2048 rows, 1.6 GiB) next to 17.3 GB of "
                                     "weights on a 32 GB Mac"},
    }


def export(out: Path | None = None) -> Path:
    import lokinfer as lk
    from lokinfer.text import convert_tokenizer
    from models.gemma4 import model as M
    from models.gemma4 import pipeline_reference as PR

    out = Path(out or Path.home() / ".cache" / "lokinfer" / "models" / MODEL_ID)
    (out / "blobs").mkdir(parents=True, exist_ok=True)
    (out / ".complete").unlink(missing_ok=True)  # incomplete until the end
    files = {n: PR.model_file(n) for n in ("tokenizer.json", "tokenizer_config.json", "generation_config.json",
                                           "config.json", "chat_template.jinja")}
    convert_tokenizer(files["tokenizer.json"], out / "tokenizer.lktok")
    (out / "chat_template.jinja").write_text(Path(files["chat_template.jinja"]).read_text())
    tcfg = json.loads(Path(files["tokenizer_config.json"]).read_text())
    gcfg = json.loads(Path(files["generation_config.json"]).read_text())
    cfg = M.CFG

    sd = M.load_weights()
    # constants as GPU aliases of the memory-mapped arrays (no copy): every view lkm_split returns then points into the
    # fold's files (M._consts reuses _lk_dev_tensor)
    for a in sd.values():
        try:
            if a.flags.c_contiguous:
                a._lk_dev_tensor = lk.from_numpy(a, device="gpu", alias=True)
        except AttributeError:
            pass
    ranges = FileRanges(sd)
    stats = {"mapped": 0, "blobs": 0}
    opts = dict(M.runtime_options("mac-gpu") or {})
    graphs = {}
    g = M.build_generate(sd, "opt", options=dict(opts))
    graphs["prefill.gpu"] = _write_graph(g, "prefill.gpu", out, ranges, stats)
    del g
    g = M.build_generate(sd, "opt", options={**opts, "model.no_head": "1"})
    graphs["prefill_kv.gpu"] = _write_graph(g, "prefill_kv.gpu", out, ranges, stats)
    del g
    g = M.build_generate(sd, "opt", options=dict(opts), token_io=True)
    graphs["decode.gpu"] = _write_graph(g, "decode.gpu", out, ranges, stats)
    del g

    eos = gcfg.get("eos_token_id")
    eos = sorted(set(eos if isinstance(eos, list) else [eos]) | {1, 106, 50})  # + details doc "Stop-set rule"
    ws, wg = cfg.kv_s * cfg.hd_s, cfg.kv_g * cfg.hd_g
    manifest = {
        "format": "lokinfer-text/1",
        "model": MODEL_ID,
        "variant": "q4_0",
        "hf": {"id": PR.HF_ID, "revision": PR.REV},
        "gguf": "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf",
        "fold": {"dir": M.WEIGHTS_DIR, "version": M.FOLD_VERSION},
        "tokenizer": "tokenizer.lktok",
        "chat_template": "chat_template.jinja",
        "special_tokens": {"bos_token": tcfg.get("bos_token"), "eos_token": tcfg.get("eos_token")},
        "stop_ids": eos,
        "reasoning": REASONING,
        "sampling_defaults": {k: gcfg[k] for k in ("temperature", "top_p", "top_k", "do_sample") if k in gcfg},
        "graphs": graphs,
        "kv_groups": [
            {"name": "sliding", "layers": cfg.layers - cfg.n_global, "width": ws, "rows": M.RING, "window": cfg.window},
            {"name": "global", "layers": cfg.n_global, "width": wg, "rows": "ctx"},
        ],
        "vocab": cfg.vocab,
        "max_positions": 262144,
        "prefill_chunk": M.PREFILL_CHUNK,
        "sha256": {n: PR.sha256(p) for n, p in files.items()},
    }
    assert M.PREFILL_CHUNK <= M.RING - cfg.window + 1, "ring rows >= window - 1 + chunk"
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "e2e_options.json").write_text(json.dumps(
        e2e_options(gcfg, manifest["sha256"]["generation_config.json"], PR.REV, PR.HF_ID), indent=1) + "\n")
    keep = {p for gr in graphs.values() for p in gr["constants"] if isinstance(p, str)}
    for p in (out / "blobs").iterdir():
        if f"blobs/{p.name}" not in keep:
            p.unlink()
    (out / ".complete").write_text("ok\n")
    print(f"constants: {stats['mapped'] / 2**30:.2f} GiB referenced in the fold, {stats['blobs'] / 2**20:.1f} MiB in blobs")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    a = ap.parse_args()
    print(export(Path(a.out) if a.out else None))
