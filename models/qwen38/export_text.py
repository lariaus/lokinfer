"""Qwen3.8 27B UD-Q5_K_M -> a lokinfer text model folder (docs/impl-notes/qwen38-27b-e2e-plan.md Q38E.4), read by
src/text/pipeline.cpp (TextModel::load). Nothing Qwen-specific on the C++ side: the manifest carries it.

    .venv/bin/python -m models.qwen38.export_text [OUT_DIR]

Layout ("lokinfer-text/1", as models/gemma4/export_text.py):
  * kv_groups: [attention: 16 layers x 1024 wide over the context; conv: the Gated DeltaNet conv ring f16[48, 4, 10240];
    ssm: the recurrent state f32[48, 6144, 128]]; the last two are "kind": "state" (lokinfer/text/pipeline.h
    stateReusablePrefix: reused only by an exact continuation or from the snapshot below); the graphs take
    (ids, pos, kv, conv, ssm);
  * state_snapshot.after = the ids of "<|im_start|>assistant\\n": the prefill stops there, copies the state groups
    (~150 MB), and a later turn whose prompt diverges after it (the template drops the previous turn's reasoning block
    and the empty thinking block the generation prompt adds) restarts from the snapshot instead of position 0;
  * zero-copy weights (models/text_export.py): constants reference byte ranges of the fold's own .npy files.
Graphs (GPU, opt variant, mac-gpu runtime options baked in): prefill (ids i64[T] -> f32[1, V] logits of the last row),
prefill_kv (non-final chunks: no head), decode (token in / token out: i64[1] read on the GPU -> argmax).
Default OUT_DIR: ~/.cache/lokinfer/models/qwen3.8-27b-q5_k_m.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL_ID = "qwen3.8-27b-q5_k_m"
REASONING = {"open": "<think>", "close": "</think>", "label": ""}
SNAPSHOT_AFTER = "<|im_start|>assistant\n"


def export(out: Path | None = None) -> Path:
    from tokenizers import Tokenizer

    from lokinfer.text import convert_tokenizer
    from models import text_export as X
    from models.qwen38 import files as FL
    from models.qwen38 import model as M
    from models.qwen38 import pipeline_reference as PR

    out = Path(out or Path.home() / ".cache" / "lokinfer" / "models" / MODEL_ID)
    (out / "blobs").mkdir(parents=True, exist_ok=True)
    (out / ".complete").unlink(missing_ok=True)  # incomplete until the end
    files = {n: PR.model_file(n) for n in ("tokenizer.json", "tokenizer_config.json", "generation_config.json",
                                           "config.json", "chat_template.jinja")}
    convert_tokenizer(files["tokenizer.json"], out / "tokenizer.lktok")
    (out / "chat_template.jinja").write_text(Path(files["chat_template.jinja"]).read_text())
    tcfg = json.loads(Path(files["tokenizer_config.json"]).read_text())
    gcfg = json.loads(Path(files["generation_config.json"]).read_text())
    hcfg = json.loads(Path(files["config.json"]).read_text())
    snap_ids = Tokenizer.from_file(files["tokenizer.json"]).encode(SNAPSHOT_AFTER, add_special_tokens=False).ids
    cfg = M.CFG

    sd = M.load_weights()
    X.alias_constants(sd)  # before any graph: _consts would read the arrays into GPU copies otherwise
    ranges = X.FileRanges(sd)
    stats = {"mapped": 0, "blobs": 0}
    opts = dict(M.runtime_options("mac-gpu") or {})
    graphs = {}
    g = M.build_generate(sd, "opt", options=dict(opts))
    graphs["prefill.gpu"] = X.write_graph(g, "prefill.gpu", out, ranges, stats, "qwen38")
    del g
    g = M.build_generate(sd, "opt", options={**opts, "model.no_head": "1"})
    graphs["prefill_kv.gpu"] = X.write_graph(g, "prefill_kv.gpu", out, ranges, stats, "qwen38")
    del g
    g = M.build_generate(sd, "opt", options=dict(opts), token_io=True)
    graphs["decode.gpu"] = X.write_graph(g, "decode.gpu", out, ranges, stats, "qwen38")
    del g

    eos = gcfg.get("eos_token_id")
    eos = sorted(set(eos if isinstance(eos, list) else [eos]) | set(M.EOS))
    n_gdn = cfg.layers - cfg.n_attn
    tc = hcfg.get("text_config", hcfg)
    manifest = {
        "format": "lokinfer-text/1",
        "model": MODEL_ID,
        "variant": "q5_k_m",
        "hf": {"id": PR.HF_ID, "revision": PR.REV},
        "gguf": FL.FILE,
        "fold": {"dir": M.WEIGHTS_DIR, "version": M.FOLD_VERSION},
        "tokenizer": "tokenizer.lktok",
        "chat_template": "chat_template.jinja",
        "special_tokens": {"bos_token": tcfg.get("bos_token"), "eos_token": tcfg.get("eos_token")},
        "stop_ids": eos,
        "reasoning": REASONING,
        "sampling_defaults": {k: gcfg[k] for k in ("temperature", "top_p", "top_k", "do_sample") if k in gcfg},
        "graphs": graphs,
        "kv_groups": [
            {"name": "attention", "layers": cfg.n_attn, "width": cfg.kv_heads * cfg.hd, "rows": "ctx"},
            {"name": "conv", "kind": "state", "dtype": "f16", "shape": [n_gdn, 4, cfg.conv_dim]},
            {"name": "ssm", "kind": "state", "dtype": "f32", "shape": [n_gdn, cfg.hv * cfg.dv, cfg.dk]},
        ],
        "state_snapshot": {"after": snap_ids, "_text": SNAPSHOT_AFTER},
        "vocab": cfg.vocab,
        "max_positions": tc.get("max_position_embeddings", 262144),
        "prefill_chunk": M.PREFILL_CHUNK,
        "sha256": {n: PR.sha256(p) for n, p in files.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    mac_gpu = {"ctx.size": 8448,
               "_why_ctx.size": "the largest dashboard scenario (8192 + 128) + margin: 16 attention layers x 64 KiB / "
                                "token = 528 MiB, + the recurrent state and its snapshot (2 x 148 MiB) next to ~19 GB "
                                "of weights on a 32 GB Mac"}
    (out / "e2e_options.json").write_text(json.dumps(
        X.e2e_options(gcfg, manifest["sha256"]["generation_config.json"], PR.REV, PR.HF_ID,
                      "models/qwen38/export_text.py", mac_gpu), indent=1) + "\n")
    X.prune_blobs(out, graphs)
    (out / ".complete").write_text("ok\n")
    print(f"constants: {stats['mapped'] / 2**30:.2f} GiB referenced in the fold, {stats['blobs'] / 2**20:.1f} MiB in blobs")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    a = ap.parse_args()
    print(export(Path(a.out) if a.out else None))
