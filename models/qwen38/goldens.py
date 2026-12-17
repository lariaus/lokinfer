"""Qwen3.8 27B UD-Q5_K_M port, golden data (docs/impl-notes/qwen38-27b-port-plan.md "Q38.5"; the rules of
docs/correctness-testing.md "Model-level 8-bit rules": a pre-quantized model is its exactly dequantized weights).

    .venv/bin/python -m models.qwen38.goldens [--cases short,medium,long]

Per case (prompt = the chat template around a request, thinking off; medium / long ask to summarize a document built
from public texts; long crosses 2048 tokens = one prefill chunk boundary):
  1. torch f16 on MPS (models/qwen38/reference_gguf.py, f16 matmuls, f32 norms / GDN state / softmax): greedy tokens
     (every later pass is teacher-forced on them).
  2. teacher-forced passes over prompt + generated tokens: torch f16 (MPS) and float64 on the exact dequantized
     weights (G-true; the GDN recurrence token by token, attention exact). Saved at the sampled rows (15 prompt rows +
     the last + every generated row): the final normed hidden state and the logits; for G-true also the argmax and the
     top-2 gap at the decode positions (the near-tie rule).
Output: ~/.cache/lokinfer/qwen38/ref/q5km_27b_<case>.npz. One model in memory at a time (run under
scripts/lk-lock /tmp/lokinfer-bigmodel.lock).
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.llama3.goldens import KOKORO_TEXTS, _rows  # noqa: E402
from models.qwen38 import reference_gguf as R  # noqa: E402

OUT = Path.home() / ".cache" / "lokinfer" / "qwen38" / "ref"
CASES = {"short": (0, 64), "medium": (500, 48), "long": (2060, 24)}  # name: (approx prompt tokens, generated)


def _document(target: int) -> str:
    import json
    paras = [t["text"] for t in json.loads(KOKORO_TEXTS.read_text())["texts"] if t["cls"] in ("paragraph", "long_paragraph")]
    doc, i = [], 0
    head = "Summarize this document in a few sentences:\n\n"
    while len(R.prompt_ids(head + "\n\n".join(doc))) < target:
        doc.append(paras[i % len(paras)])
        i += 1
    return head + "\n\n".join(doc)


def prompts() -> dict:
    out = {}
    for name, (target, gen) in CASES.items():
        user = "Explain in three sentences how a bicycle stays upright." if target == 0 else _document(target)
        out[name] = (R.prompt_ids(user), gen)
    return out


@torch.no_grad()
def teacher_forced(model, seq: np.ndarray, rows: np.ndarray):
    """The whole sequence in one layer-major pass (the reference's attention and GDN recurrence are exact per row, so
    chunking would only reorder float64 sums); the sampled rows' hidden states and logits."""
    h = R.forward(model, seq)
    hs = h[torch.from_numpy(rows).to(h.device)]
    lg = R.logits(model, hs)
    return rows, hs.cpu().double().numpy(), lg.cpu().double().numpy()


def main():
    want = sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else None
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(12)
    ps = {k: v for k, v in prompts().items() if want is None or k in want}
    data = {k: {"prompt": ids} for k, (ids, _) in ps.items()}
    tok = R.tokenizer()
    t0 = time.time()
    m = R.load_model(torch.float16, "mps")
    for k, (ids, gen) in ps.items():
        toks = R.greedy(m, ids, gen)
        seq = np.concatenate([ids, np.asarray(toks, np.int64)])
        rows = _rows(len(ids), len(seq))
        sel, h, lg = teacher_forced(m, seq, rows)
        assert np.isfinite(h).all() and np.isfinite(lg).all(), f"{k}: torch f16 not finite"
        data[k].update(tokens=np.asarray(toks, np.int64), rows=sel, torch16_h=h.astype(np.float32),
                       torch16_logits=lg.astype(np.float32))
        print(f"{k}: prompt {len(ids)}, generated {len(toks)} (torch f16, {time.time()-t0:.0f} s): "
              f"{tok.decode(toks)!r}", flush=True)
    del m
    torch.mps.empty_cache()
    m = R.load_model(torch.float64, "cpu")
    for k in ps:
        ids, toks = data[k]["prompt"], data[k]["tokens"]
        seq = np.concatenate([ids, toks])
        sel, h, lg = teacher_forced(m, seq, data[k]["rows"])
        d = data[k]
        d["g_true_h"], d["g_true_logits"] = h, lg
        dec = sel >= len(ids) - 1
        srt = np.sort(lg[dec], axis=1)
        d["g_true_argmax"] = lg[dec].argmax(1)
        d["g_true_margin"] = srt[:, -1] - srt[:, -2]
        np.savez(OUT / f"q5km_27b_{k}.npz", **{a: (b.astype(np.float32) if a.endswith("_logits") else b)
                                               for a, b in d.items()})
        flips = int((d["g_true_argmax"][:len(toks)] != toks[:len(d["g_true_argmax"])]).sum())
        print(f"{k}: G-true done ({time.time()-t0:.0f} s); f16 tokens vs f64 argmax differ at {flips} positions, "
              f"min gap {d['g_true_margin'].min():.4f}", flush=True)


if __name__ == "__main__":
    main()
