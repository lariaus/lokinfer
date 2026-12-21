"""Shared pieces of the text model folder exporters (models/<family>/export_text.py; "lokinfer-text/1", read by
src/text/pipeline.cpp): zero-copy weights and the E2E defaults file.

Zero-copy weights: a constant that lies inside one of the fold's memory-mapped .npy files is recorded as
{"file": <absolute path>, "offset", "size"} (the pipeline maps the fold's own file: no second copy on disk or in
memory); only the small rest (tables built in memory) becomes blobs/<sha256>. Re-export after a re-fold (the offsets
point into those files; the manifest records the fold version).
"""
import bisect
import hashlib
import os
from pathlib import Path

import numpy as np

TARGETS = ("mac-gpu", "mac-cpu", "iphone-gpu", "iphone-cpu")


def metadata(family: str) -> list:
    import lokinfer as lk
    from lokinfer.compiler import runtime_options_metadata
    return runtime_options_metadata({t: lk.runtime_options(family, t) or {} for t in TARGETS})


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


def alias_constants(sd: dict) -> None:
    """Constants as GPU aliases of the memory-mapped arrays (no copy): every view lkm_split returns then points into
    the fold's files (the models' _consts reuse _lk_dev_tensor)."""
    import lokinfer as lk
    for a in sd.values():
        try:
            if isinstance(a, np.ndarray) and a.flags.c_contiguous:
                a._lk_dev_tensor = lk.from_numpy(a, device="gpu", alias=True)
        except AttributeError:
            pass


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


def write_graph(model, name: str, out: Path, files: FileRanges, stats: dict, family: str,
                runtime_options: dict | None = None) -> dict:
    """runtime_options: {device: {key: value}} baked into the skeleton instead of the family's runtime_options.json
    (a model whose tuned settings live in its code, e.g. MN5_OPTIONS: the C++ runtime then selects the same kernels)."""
    from lokinfer import _lokinfer as C
    from lokinfer.compiler import runtime_options_metadata
    model._drain()
    meta = runtime_options_metadata(runtime_options) if runtime_options is not None else metadata(family)
    skeleton, views = C.lkm_split(model._model, model._externals, meta)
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


def prune_blobs(out: Path, graphs: dict) -> None:
    keep = {p for gr in graphs.values() for p in gr["constants"] if isinstance(p, str)}
    for p in (out / "blobs").iterdir():
        if f"blobs/{p.name}" not in keep:
            p.unlink()


def e2e_options(gcfg: dict, gen_sha: str, rev: str, hf_id: str, writer: str, mac_gpu: dict) -> dict:
    """E2E defaults (details doc "E2E Pipeline Configurable"): generation_config.json's sampling in "*", bench
    constraints (greedy, no EOS, thinking off), the chat turn bound, `mac_gpu` (the context size with its reason)."""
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
                    f"by {writer}.",
        "_generation_config": {"source": f"hf:{hf_id}@{rev}/generation_config.json", "sha256": gen_sha,
                               "imported": imported},
        "*": star,
        "*/bench": {"sampler.temperature": 0, "stop.ignore_eos": True, "template.thinking": "off"},
        "*/chat": {"gen.max_output_tokens": 4096,
                   "_why_gen.max_output_tokens": "a turn must end; the context still bounds it"},
        "mac-gpu": mac_gpu,
    }
