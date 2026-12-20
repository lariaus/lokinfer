"""Mistral 5 Nano (NemoChonk-Nano-95B-A7B MXFP4 GGUF) golden data, generated once (docs/impl-notes/mn5-port-plan.md
"Correctness plan"; docs/correctness-testing.md: a pre-quantized model is its exactly dequantized weights).

    .venv/bin/python -m models.mn5.goldens [--cases short,medium,long]

The model does not fit in RAM, so no engine runs it "normally" here:
  1. Greedy tokens from llama.cpp on the same GGUF (an independent engine; out of core with its MoE cache).
  2. One float64 teacher-forced pass of the PyTorch reference (models/mn5/reference_gguf.py) over prompt + tokens for
     every case at once, block by block (one block's weights resident at a time). Saved at the sampled rows (15 prompt
     rows + the last + every generated row): the final normed hidden state and the logits; at the decode rows the f64
     argmax and top-2 margin; per row the smallest router gap over the 28 MoE layers (10th - 11th selection score: a
     near-tie where another engine's rounding may pick another expert); the routed expert ids of every position and
     layer (routing traces for the expert-cache studies).
  The f64 argmax vs llama.cpp's tokens is the cross-engine check (flips only expected at tiny margins / router gaps).
Cases: short (a question), medium (~500-token document summary), long (~2300 tokens: crosses the 2048-key DSA top-k
edge, so the lightning indexer selects keys). Output: ~/.cache/lokinfer/mn5/ref/<case>.npz.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.llama3.goldens import KOKORO_TEXTS, _rows  # noqa: E402
from models.mn5 import reference_gguf as R  # noqa: E402

OUT = Path.home() / ".cache" / "lokinfer" / "mn5" / "ref"
LLAMA_BIN = Path(os.environ.get("LOKINFER_MN5_LLAMACPP_BIN",
                                Path.home() / "i" / "lokinfer-baselines" / "llama.cpp-mn5" / "build" / "bin"))
CASES = {"short": (0, 64), "medium": (500, 48), "long": (2300, 32)}  # name: (approx prompt tokens, generated)
PORT = 8199


def chat_text(user: str) -> str:
    """The GGUF's chat template around one user message (default reasoning effort)."""
    import jinja2
    tmpl = R.Weights().g.meta["tokenizer.chat_template"]
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(RuntimeError(m))
    return env.from_string(tmpl).render(messages=[{"role": "user", "content": user}], add_generation_prompt=True,
                                        bos_token="<s>", eos_token="</s>")


def tokenize(text: str) -> np.ndarray:
    """llama.cpp's tokenizer on the GGUF's vocabulary (special tokens parsed; the text carries its own <s>)."""
    r = subprocess.run([str(LLAMA_BIN / "llama-tokenize"), "-m", R.path(), "--stdin", "--ids", "--no-bos",
                        "--log-disable"], input=text, capture_output=True, text=True, check=True)
    return np.array(json.loads(r.stdout.strip().splitlines()[-1]), np.int64)


def _document(target: int) -> str:
    paras = [t["text"] for t in json.loads(KOKORO_TEXTS.read_text())["texts"]
             if t["cls"] in ("paragraph", "long_paragraph")]
    head = "Summarize this document in a few sentences:\n\n"
    doc, i, step = [], 0, 8
    while True:
        doc.extend(paras[(i + j) % len(paras)] for j in range(step))
        i += step
        if len(tokenize(chat_text(head + "\n\n".join(doc)))) >= target:
            return head + "\n\n".join(doc)


def prompts() -> dict:
    out = {}
    for name, (target, gen) in CASES.items():
        user = "Explain in three sentences how a bicycle stays upright." if target == 0 else _document(target)
        out[name] = (tokenize(chat_text(user)), gen)
    return out


def _post(path: str, body: dict) -> dict:
    """POST, waiting while the server still answers 503 (model loading)."""
    for _ in range(900):
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code != 503:
                raise
            time.sleep(1)
    raise TimeoutError("llama-server stayed unavailable")


def llamacpp_greedy(cases: dict, log=print) -> dict:
    """Greedy continuations from llama-server (Metal, experts on the CPU side through its MoE cache)."""
    cmd = [str(LLAMA_BIN / "llama-server"), "-m", R.path(), "-ngl", "99", "-cmoe", "--moe-cache-mib", "8000",
           "-c", "4096", "-np", "1", "--port", str(PORT), "--host", "127.0.0.1", "--no-warmup", "-fa", "on", "--no-repack"]
    srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(OUT / "llama-server.log", "w"))
    try:
        for _ in range(600):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if b"ok" in r.read():
                        break
            except OSError:
                pass
            if srv.poll() is not None:
                raise RuntimeError(f"llama-server exited ({srv.returncode})")
            time.sleep(1)
        out = {}
        for k, (ids, gen) in cases.items():
            d = _post("/completion", {"prompt": ids.tolist(), "n_predict": gen, "temperature": 0, "top_k": 1,
                                      "return_tokens": True, "cache_prompt": False, "ignore_eos": True})
            out[k] = np.array(d["tokens"], np.int64)
            log(f"{k}: llama.cpp prompt {len(ids)}, generated {len(out[k])}, {d['timings']['prompt_per_second']:.1f} "
                f"/ {d['timings']['predicted_per_second']:.2f} tok/s: {d['content'][:120]!r}")
        return out
    finally:
        srv.terminate()
        srv.wait()


def main():
    want = sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else None
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(10)
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)

    ps = {k: v for k, v in prompts().items() if want is None or k in want}
    toks = llamacpp_greedy(ps, log)
    seqs = [np.concatenate([ps[k][0], toks[k]]) for k in ps]
    out = R.run(seqs, R.Weights(dtype=torch.float64), logits_last=0, log=log)
    W = R.Weights(dtype=torch.float64)
    for (k, (ids, _)), seq, o in zip(ps.items(), seqs, out):
        rows = _rows(len(ids), len(seq))
        h = o["final"][torch.from_numpy(rows)]
        lg = R.lm_head(W, h).numpy()
        dec = rows >= len(ids) - 1
        srt = np.sort(lg[dec], axis=1)
        layers = sorted(o["routes"])
        gaps = np.min(np.stack([o["route_gaps"][il] for il in layers]), axis=0)
        d = dict(prompt=ids, tokens=toks[k], rows=rows, g_true_h=h.numpy(), g_true_logits=lg.astype(np.float32),
                 g_true_argmax=lg[dec].argmax(1), g_true_margin=srt[:, -1] - srt[:, -2],
                 g_true_router_gap=gaps[rows], moe_layers=np.array(layers),
                 routes=np.stack([o["routes"][il] for il in layers]).astype(np.int16))
        np.savez(OUT / f"{k}.npz", **d)
        n = len(toks[k])
        am = d["g_true_argmax"][:n]
        flips = np.nonzero(am != toks[k][:len(am)])[0]
        log(f"{k}: saved; llama.cpp tokens vs f64 argmax differ at {len(flips)} / {n} positions "
            f"(first {flips[:5].tolist()}, margins {d['g_true_margin'][flips[:5]].round(4).tolist()}); "
            f"min margin {d['g_true_margin'].min():.4f}, min router gap {d['g_true_router_gap'].min():.5f}")


if __name__ == "__main__":
    main()
