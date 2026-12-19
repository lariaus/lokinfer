"""Gemma 4 26B-A4B QAT Q4_0 port, golden data (docs/impl-notes/gemma4-26b-port-plan.md "Golden data"; the rules of
docs/correctness-testing.md "Model-level 8-bit rules": a pre-quantized model is its exactly dequantized weights).

    .venv/bin/python -m models.gemma4moe.goldens [--cases short,medium,long] [--skip-f16w]
    .venv/bin/python -m models.gemma4moe.goldens --router-gaps [--cases ...]   # only add g_true_router_gap

Per case (prompt = the chat template around a request; medium / long ask to summarize a document built from public
texts; long crosses the 1024-token sliding window):
  1. torch f16 on MPS (weights rounded once to f16): greedy tokens (every later pass is teacher-forced on them).
  2. teacher-forced passes over prompt + generated tokens (chunked like the caller contract): torch f16 (MPS), float64
     on the exact dequantized weights (G-true), float64 on the f16-rounded weights (G-f16w). Saved at the sampled rows
     (15 prompt rows + the last + every generated row): the final normed hidden state and the soft-capped logits; for
     G-true also the argmax and the top-2 gap at the decode positions (the near-tie rule), and g_true_router_gap: per
     sampled row, the smallest gap between the 8th and the 9th router logit over the 30 layers (a router near-tie:
     an f16 run may select another expert there, a discrete jump in that row's logits).
Output: ~/.cache/lokinfer/gemma4moe/ref/q4_0_26b_<case>.npz. One model in memory at a time.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.gemma4moe import reference_gguf as G  # noqa: E402
from models.llama3.goldens import KOKORO_TEXTS, _rows  # noqa: E402

OUT = Path.home() / ".cache" / "lokinfer" / "gemma4moe" / "ref"
CASES = {"short": (0, 64), "medium": (500, 64), "long": (2050, 32)}  # name: (approx prompt tokens, generated)


def _document(target: int) -> str:
    import json
    paras = [t["text"] for t in json.loads(KOKORO_TEXTS.read_text())["texts"] if t["cls"] in ("paragraph", "long_paragraph")]
    doc, i = [], 0
    head = "Summarize this document in a few sentences:\n\n"
    while len(G.prompt_ids(head + "\n\n".join(doc))) < target:
        doc.append(paras[i % len(paras)])
        i += 1
    return head + "\n\n".join(doc)


def prompts() -> dict:
    out = {}
    for name, (target, gen) in CASES.items():
        user = "Explain in three sentences how a bicycle stays upright." if target == 0 else _document(target)
        out[name] = (G.prompt_ids(user), gen)
    return out


class RouterGaps:
    """Hooks every layer's router projection: per position, min over layers of (8th - 9th largest router logit)."""

    def __init__(self, model, k=8):
        self.per_layer = [[] for _ in model.model.layers]
        self.hooks = [layer.router.proj.register_forward_hook(self._hook(i, k)) for i, layer in
                      enumerate(model.model.layers)]

    def _hook(self, i, k):
        def f(_mod, _inp, out):
            srt = torch.sort(out.detach().reshape(-1, out.shape[-1]).double(), dim=-1, descending=True).values
            self.per_layer[i].append((srt[:, k - 1] - srt[:, k]).cpu().numpy())
        return f

    def gaps(self) -> np.ndarray:
        for h in self.hooks:
            h.remove()
        return np.min(np.stack([np.concatenate(c) for c in self.per_layer]), axis=0)


@torch.no_grad()
def teacher_forced(model, seq: np.ndarray, rows: np.ndarray, gaps_out: dict | None = None):
    keep = {}
    rg = RouterGaps(model) if gaps_out is not None else None

    def on_rows(s, e, h):
        sel = rows[(rows >= s) & (rows < e)]
        if len(sel):
            keep[int(s)] = (sel, h[torch.from_numpy(sel - s).to(h.device)].detach())

    G.forward(model, seq, on_rows=on_rows)
    if rg is not None:
        gaps_out["gaps"] = rg.gaps()
    sel = np.concatenate([keep[k][0] for k in sorted(keep)])
    h = torch.cat([keep[k][1] for k in sorted(keep)])
    lg = G.logits(model, h)
    return sel, h.cpu().double().numpy(), lg.cpu().double().numpy()


def router_gaps(want):
    """Adds g_true_router_gap to existing golden files (one G-true teacher-forced pass with the router hooks)."""
    torch.set_num_threads(12)
    m = G.load_model(torch.float64, "cpu", weights="true")
    for k in [c for c in CASES if want is None or c in want]:
        f = OUT / f"q4_0_26b_{k}.npz"
        d = dict(np.load(f))
        seq = np.concatenate([d["prompt"], d["tokens"]])
        out = {}
        sel, _, lg = teacher_forced(m, seq, d["rows"], out)
        assert np.array_equal(sel, d["rows"]), k
        dr = np.abs(lg - d["g_true_logits"]).max(1)  # the same f64 pass (thread-order noise only)
        print(f"{k}: re-run G-true logits max |diff| per row: " + " ".join(f"{r}:{x:.1e}" for r, x in zip(sel, dr)),
              flush=True)
        assert dr.max() < 1e-2, (k, float(dr.max()))
        assert len(out["gaps"]) == len(seq), (len(out["gaps"]), len(seq))
        d["g_true_router_gap"] = out["gaps"][sel]
        np.savez(f, **d)
        print(f"{k}: router gaps saved; min {d['g_true_router_gap'].min():.4f}, "
              f"rows < 0.01: {int((d['g_true_router_gap'] < 0.01).sum())} / {len(sel)}", flush=True)


def main():
    want = sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else None
    if "--router-gaps" in sys.argv:
        return router_gaps(want)
    passes = ("true",) if "--skip-f16w" in sys.argv else ("true", "f16w")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(12)
    ps = {k: v for k, v in prompts().items() if want is None or k in want}
    data = {k: {"prompt": ids} for k, (ids, _) in ps.items()}
    t0 = time.time()
    m = G.load_model(torch.float16, "mps", weights="f16w")
    for k, (ids, gen) in ps.items():
        toks = G.greedy(m, ids, gen)
        seq = np.concatenate([ids, np.asarray(toks, np.int64)])
        rows = _rows(len(ids), len(seq))
        sel, h, lg = teacher_forced(m, seq, rows)
        assert np.isfinite(h).all() and np.isfinite(lg).all(), f"{k}: torch f16 not finite"
        data[k].update(tokens=np.asarray(toks, np.int64), rows=sel, torch16_h=h.astype(np.float32),
                       torch16_logits=lg.astype(np.float32))
        print(f"{k}: prompt {len(ids)}, generated {len(toks)} (torch f16, {time.time()-t0:.0f} s): "
              f"{G.tokenizer().decode(toks)!r}", flush=True)
    del m
    torch.mps.empty_cache()
    for w in passes:
        m = G.load_model(torch.float64, "cpu", weights=w)
        for k in ps:
            ids, toks = data[k]["prompt"], data[k]["tokens"]
            seq = np.concatenate([ids, toks])
            out = {} if w == "true" else None
            sel, h, lg = teacher_forced(m, seq, data[k]["rows"], out)
            data[k][f"g_{w}_h"], data[k][f"g_{w}_logits"] = h, lg
            if out is not None:
                data[k]["g_true_router_gap"] = out["gaps"][sel]
            if w == "true":
                dec = sel >= len(ids) - 1
                srt = np.sort(lg[dec], axis=1)
                data[k]["g_true_argmax"] = lg[dec].argmax(1)
                data[k]["g_true_margin"] = srt[:, -1] - srt[:, -2]
            print(f"{k}: G-{w} done ({time.time()-t0:.0f} s)", flush=True)
            d = data[k]
            np.savez(OUT / f"q4_0_26b_{k}.npz", **{a: (b.astype(np.float32) if a.endswith("_logits") else b)
                                                   for a, b in d.items()})
        del m
    for k, d in data.items():
        flips = int((d["g_true_argmax"][:len(d["tokens"])] != d["tokens"][:len(d["g_true_argmax"])]).sum())
        print(f"{k}: saved; f16 tokens vs f64 argmax differ at {flips} positions, min gap {d['g_true_margin'].min():.4f}")


if __name__ == "__main__":
    main()
