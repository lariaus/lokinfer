"""Llama 3 f16 port, golden data (docs/impl-notes/llama3-f16-port-plan.md "Golden data").

    .venv/bin/python -m models.llama3.goldens 1b|8b|3b [--cases short,medium,long,xlong] [--format q8|q4]

--format q8 (the 8-bit port, docs/impl-notes/llama3-q8-port-plan.md): the MLX 8-bit checkpoint of the size
(models/llama3/reference_q8.py). G-true = float64 on the exact dequantized weights (scale * q + bias), G-f16w = the
dequantized weights rounded once to f16 (MLX's dequant), torch f16 = MPS on the f16w weights. Same prompts (same
tokenizer). Output q8_<size>_<case>.npz. --format q4 (the 4-bit port, docs/impl-notes/llama3-q4-port-plan.md): the same
on the MLX 4-bit checkpoint (reference_q8 size "<size>-q4"), output q4_<size>_<case>.npz. --format q8_0 (the GGUF
ports, docs/impl-notes/llama3-gguf-port-plan.md): the llama.cpp GGUF file (reference_gguf size "<size>-q8_0"), output
q8_0_<size>_<case>.npz; --format q4_k_m the same on the Q4_K_M file (q4_k_m_<size>_<case>.npz).
--format mxfp8 / mxfp4 (the MX ports, docs/impl-notes/llama3-mx-port-plan.md): the mlx_lm.convert MX checkpoint
(reference_mx size "<size>-mxfp8"), output mxfp8_<size>_<case>.npz.

Per case (prompt = the chat template around a request; long cases ask to summarize a document built from public
texts):
  1. torch f16 on MPS: greedy tokens (the sequence every later pass is teacher-forced on).
  2. teacher-forced passes over prompt + generated tokens (one forward, chunked like the caller contract):
     torch f16 (MPS), float64 on the true bf16 weights (G-true), float64 on the f16-rounded weights (G-f16w).
     Saved per pass at the sampled rows (16 prompt rows incl. the last + every generated row): the final normed
     hidden state and the f32 logits; for G-true also the argmax and the top-2 gap at the decode positions (the
     near-tie rule).
Output: ~/.cache/lokinfer/llama3/ref/<size>_<case>.npz. One model in memory at a time (bigmodel lock outside).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.llama3 import reference as R  # noqa: E402
from models.llama3 import reference_q8 as Q  # noqa: E402

OUT = Path.home() / ".cache" / "lokinfer" / "llama3" / "ref"
CASES = {  # name: (approx prompt tokens, generated tokens)
    "short": (0, 64), "medium": (500, 64), "long": (2050, 32),
}
XLONG = {"8b": (4100, 16), "1b": (8100, 16), "3b": (8100, 16)}
KOKORO_TEXTS = Path(__file__).resolve().parents[2] / "tests" / "e2e" / "kokoro" / "texts.json"


def _document(size: str, target: int) -> str:
    """Public paragraphs (the Kokoro e2e corpus) concatenated until the prompt reaches ~target tokens."""
    paras = [t["text"] for t in json.loads(KOKORO_TEXTS.read_text())["texts"] if t["cls"] in ("paragraph", "long_paragraph")]
    doc, i = [], 0
    while len(R.prompt_ids(size, "Summarize this document in a few sentences:\n\n" + "\n\n".join(doc))) < target:
        doc.append(paras[i % len(paras)])
        i += 1
    return "Summarize this document in a few sentences:\n\n" + "\n\n".join(doc)


def prompts(size: str) -> dict:
    cases = dict(CASES, xlong=XLONG[size])
    out = {}
    for name, (target, gen) in cases.items():
        user = "Explain in three sentences how a bicycle stays upright." if target == 0 else _document(size, target)
        out[name] = (R.prompt_ids(size, user), gen)
    return out


def _rows(n_prompt: int, n_total: int) -> np.ndarray:
    """Sampled rows: 15 spread over the prompt + its last row + every generated row (positions whose output picks
    the next token: the last prompt row and the generated rows except the last one)."""
    spread = np.unique(np.linspace(0, n_prompt - 2, 15).astype(np.int64)) if n_prompt > 2 else np.array([], np.int64)
    return np.unique(np.concatenate([spread, np.arange(n_prompt - 1, n_total)]))


@torch.no_grad()
def teacher_forced(model, seq: np.ndarray, rows: np.ndarray):
    keep = {}

    def on_rows(s, e, h):
        sel = rows[(rows >= s) & (rows < e)]
        if len(sel):
            keep[int(s)] = (sel, h[torch.from_numpy(sel - s).to(h.device)].detach())

    R.forward(model, seq, on_rows=on_rows)
    sel = np.concatenate([keep[k][0] for k in sorted(keep)])
    h = torch.cat([keep[k][1] for k in sorted(keep)])
    lg = R.logits(model, h)
    return sel, h.cpu().double().numpy(), lg.cpu().double().numpy()


def main():
    size = sys.argv[1]
    want = (sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else None)
    fmt = sys.argv[sys.argv.index("--format") + 1] if "--format" in sys.argv else ""
    if fmt not in ("", "q8", "q4", "q8_0", "q4_k_m", "mxfp8", "mxfp4"):
        raise SystemExit("--format: q8, q4, q8_0, q4_k_m, mxfp8 or mxfp4")
    q8 = fmt != ""  # a quantized MLX checkpoint (8 or 4 bits)
    tag = f"{fmt}_" if q8 else ""

    def load(dtype, device, weights="true"):
        if fmt in ("mxfp8", "mxfp4"):  # MLX microscaling (the MX ports, reference_mx)
            from models.llama3 import reference_mx as X
            return X.load_model(f"{size}-{fmt}", dtype, device, weights="f16w" if dtype == torch.float16 else weights)
        if fmt in ("q8_0", "q4_k_m"):
            from models.llama3 import reference_gguf as G
            return G.load_model(f"{size}-{fmt}", dtype, device, weights="f16w" if dtype == torch.float16 else weights)
        if q8:  # f16 on MPS: the f16-rounded dequantized weights (f16 arithmetic on the dequant would add error)
            qs = size if fmt == "q8" else f"{size}-q4"
            return Q.load_model(qs, dtype, device, weights="f16w" if dtype == torch.float16 else weights)
        return R.load_model(size, dtype, device, weights=weights)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(12)
    ps = {k: v for k, v in prompts(size).items() if want is None or k in want}
    data = {k: {"prompt": ids} for k, (ids, _) in ps.items()}
    t0 = time.time()
    m = load(torch.float16, "mps")
    for k, (ids, gen) in ps.items():
        toks = R.greedy(m, ids, gen)
        seq = np.concatenate([ids, np.asarray(toks, np.int64)])
        rows = _rows(len(ids), len(seq))
        sel, h, lg = teacher_forced(m, seq, rows)
        data[k].update(tokens=np.asarray(toks, np.int64), rows=sel, torch16_h=h.astype(np.float32),
                       torch16_logits=lg.astype(np.float32))
        print(f"{size} {k}: prompt {len(ids)}, generated {len(toks)} (torch f16, {time.time()-t0:.0f} s)", flush=True)
    del m
    torch.mps.empty_cache()
    for w in ("true", "f16w"):
        m = load(torch.float64, "cpu", w)
        for k in ps:
            ids, toks = data[k]["prompt"], data[k]["tokens"]
            seq = np.concatenate([ids, toks])
            sel, h, lg = teacher_forced(m, seq, data[k]["rows"])
            data[k][f"g_{w}_h"], data[k][f"g_{w}_logits"] = h, lg.astype(np.float64)
            if w == "true":  # the near-tie rule: per decode position (last prompt row onward) the f64 argmax + gap
                dec = sel >= len(ids) - 1
                srt = np.sort(lg[dec], axis=1)
                data[k]["g_true_argmax"] = lg[dec].argmax(1)
                data[k]["g_true_margin"] = srt[:, -1] - srt[:, -2]
            print(f"{size} {k}: G-{w} done ({time.time()-t0:.0f} s)", flush=True)
        del m
    for k, d in data.items():
        # f64 logits are big (rows x 128256 x 8 B): keep them as f32 (errors are measured against f64 hidden states)
        for key in list(d):
            if key.endswith("_logits"):
                d[key] = d[key].astype(np.float32)
        np.savez(OUT / f"{tag}{size}_{k}.npz", **d)
        flips = int((d["g_true_argmax"][:len(d["tokens"])] != d["tokens"][:len(d["g_true_argmax"])]).sum())
        print(f"{size} {k}: saved; f16 tokens vs f64 argmax differ at {flips} positions, min gap {d['g_true_margin'].min():.4f}")


if __name__ == "__main__":
    main()
