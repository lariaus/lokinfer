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
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL_ID = "gemma-4-31b-it-qat-q4_0"
REASONING = {"open": "<|channel>", "close": "<channel|>", "label": "thought\n"}


def export(out: Path | None = None) -> Path:
    from lokinfer.text import convert_tokenizer
    from models.gemma4 import model as M
    from models.gemma4 import pipeline_reference as PR
    from models import text_export as X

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
    X.alias_constants(sd)
    ranges = X.FileRanges(sd)
    stats = {"mapped": 0, "blobs": 0}
    opts = dict(M.runtime_options("mac-gpu") or {})
    graphs = {}
    g = M.build_generate(sd, "opt", options=dict(opts))
    graphs["prefill.gpu"] = X.write_graph(g, "prefill.gpu", out, ranges, stats, "gemma4")
    del g
    g = M.build_generate(sd, "opt", options={**opts, "model.no_head": "1"})
    graphs["prefill_kv.gpu"] = X.write_graph(g, "prefill_kv.gpu", out, ranges, stats, "gemma4")
    del g
    g = M.build_generate(sd, "opt", options=dict(opts), token_io=True)
    graphs["decode.gpu"] = X.write_graph(g, "decode.gpu", out, ranges, stats, "gemma4")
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
        "tool_format": "gemma4",  # the server's tool-call parser (lokinfer/text/output_parser.h)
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
    mac_gpu = {"ctx.size": 8448,
               "_why_ctx.size": "the largest dashboard scenario (8192 + 128) + margin: 10 global layers x 80 KiB / token "
                                "= 660 MiB, + the sliding ring (2048 rows, 1.6 GiB) next to 17.3 GB of weights on a 32 GB "
                                "Mac"}
    (out / "e2e_options.json").write_text(json.dumps(
        X.e2e_options(gcfg, manifest["sha256"]["generation_config.json"], PR.REV, PR.HF_ID,
                      "models/gemma4/export_text.py", mac_gpu), indent=1) + "\n")
    X.prune_blobs(out, graphs)
    (out / ".complete").write_text("ok\n")
    print(f"constants: {stats['mapped'] / 2**30:.2f} GiB referenced in the fold, {stats['blobs'] / 2**20:.1f} MiB in blobs")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    a = ap.parse_args()
    print(export(Path(a.out) if a.out else None))
