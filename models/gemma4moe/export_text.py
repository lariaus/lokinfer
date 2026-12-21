"""Gemma 4 26B-A4B -> a lokinfer text model folder (docs/impl-notes/gemma4-26b-e2e-plan.md G26E.4), read by
src/text/pipeline.cpp (TextModel::load). Nothing model-specific on the C++ side: the manifest carries it.

    .venv/bin/python -m models.gemma4moe.export_text [OUT_DIR]

As models/gemma4/export_text.py (same tokenizer, template, reasoning markers and stop ids; the 26B's files are the
31B's bytes): kv_groups [sliding: 25 layers x 2048 wide, a ring of 2048 rows, window 1024; global: 5 layers x 1024,
linear]; weights referenced in the fold (models/text_export.py). Graphs (GPU, opt variant, mac-gpu runtime options
baked in): prefill = the general graph (ids i64[T] -> f32[1, V] soft-capped logits of the last row), prefill_kv = the
same without the head (non-final chunks), decode = the T = 1 graph (the dense MLP fused into the experts' grids) with
token in / token out (i64[1] read on the GPU -> argmax); decode_b2 = that step for 2 sessions as one forward
(lokinfer-server's batched slots, model.build_decode_batch).
Default OUT_DIR: ~/.cache/lokinfer/models/gemma-4-26b-a4b-it-qat-q4_0.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL_ID = "gemma-4-26b-a4b-it-qat-q4_0"
BATCH_DECODE = (2,)  # decode_b<N>.gpu graphs for lokinfer-server's concurrent slots


def model_file(name: str) -> str:
    from huggingface_hub import hf_hub_download
    from models.gemma4 import pipeline_reference as PR
    return hf_hub_download(PR.HF_26B, name, revision=PR.REV_26B)


def export(out: Path | None = None) -> Path:
    from lokinfer.text import convert_tokenizer
    from models import text_export as X
    from models.gemma4 import export_text as G31
    from models.gemma4 import pipeline_reference as PR
    from models.gemma4moe import model as M

    out = Path(out or Path.home() / ".cache" / "lokinfer" / "models" / MODEL_ID)
    (out / "blobs").mkdir(parents=True, exist_ok=True)
    (out / ".complete").unlink(missing_ok=True)  # incomplete until the end
    files = {n: model_file(n) for n in ("tokenizer.json", "tokenizer_config.json", "generation_config.json",
                                        "config.json", "chat_template.jinja")}
    convert_tokenizer(files["tokenizer.json"], out / "tokenizer.lktok")
    (out / "chat_template.jinja").write_text(Path(files["chat_template.jinja"]).read_text())
    tcfg = json.loads(Path(files["tokenizer_config.json"]).read_text())
    gcfg = json.loads(Path(files["generation_config.json"]).read_text())
    cfg = M.CFG

    sd = M.load_weights()
    X.alias_constants(sd)
    ranges = X.FileRanges(sd)
    stats = {"mapped": 0, "blobs": 0}
    opts = dict(M.runtime_options("mac-gpu") or {})
    opts.pop("model.dec_graph", None)  # the E2E graphs are picked explicitly below
    graphs = {}
    for name, kw in (("prefill.gpu", {"decode": False}),
                     ("prefill_kv.gpu", {"decode": False, "no_head": True}),
                     ("decode.gpu", {"decode": True, "token_io": True})):
        g = M._build_opt_graph(sd, dict(opts), **kw)
        graphs[name] = X.write_graph(g, name, out, ranges, stats, "gemma4moe")
        del g
    for nb in BATCH_DECODE:  # lokinfer-server: the decode step of nb slots as one forward (Generation::stepBatch)
        g = M.build_decode_batch(sd, nb, dict(opts))
        graphs[f"decode_b{nb}.gpu"] = X.write_graph(g, f"decode_b{nb}.gpu", out, ranges, stats, "gemma4moe")
        del g

    eos = gcfg.get("eos_token_id")
    eos = sorted(set(eos if isinstance(eos, list) else [eos]) | {1, 106, 50})  # + details doc "Stop-set rule"
    ws, wg = cfg.kv_s * cfg.hd_s, cfg.kv_g * cfg.hd_g
    manifest = {
        "format": "lokinfer-text/1",
        "model": MODEL_ID,
        "variant": "q4_0",
        "hf": {"id": PR.HF_26B, "revision": PR.REV_26B},
        "gguf": "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
        "fold": {"dir": M.WEIGHTS_DIR, "version": M.FOLD_VERSION},
        "tokenizer": "tokenizer.lktok",
        "chat_template": "chat_template.jinja",
        "special_tokens": {"bos_token": tcfg.get("bos_token"), "eos_token": tcfg.get("eos_token")},
        "stop_ids": eos,
        "tool_format": "gemma4",  # the server's tool-call parser (lokinfer/text/output_parser.h)
        "reasoning": G31.REASONING,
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
    mac_gpu = {"ctx.size": 8448,
               "_why_ctx.size": "the largest dashboard scenario (8192 + 128) + margin: 5 global layers x 20 KiB / token "
                                "= 165 MiB, + the sliding ring (2048 rows, 400 MiB) next to 14.6 GB of weights on a 32 "
                                "GB Mac"}
    (out / "e2e_options.json").write_text(json.dumps(
        X.e2e_options(gcfg, manifest["sha256"]["generation_config.json"], PR.REV_26B, PR.HF_26B,
                      "models/gemma4moe/export_text.py", mac_gpu), indent=1) + "\n")
    X.prune_blobs(out, graphs)
    (out / ".complete").write_text("ok\n")
    print(f"constants: {stats['mapped'] / 2**30:.2f} GiB referenced in the fold, {stats['blobs'] / 2**20:.1f} MiB in blobs")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    a = ap.parse_args()
    print(export(Path(a.out) if a.out else None))
