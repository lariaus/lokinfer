"""Speed at context depth through a server's OpenAI endpoint (the llama-bench `-d` convention, served like
llama-benchy --enable-prefix-caching): one conversation per engine grows to each depth D with untimed turns, then
one timed turn appends ~APPEND tokens and generates OSL tokens over the cached context.

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python -m bench.server.depth --model mn5-mxfp4-256k \
        --engines lokinfer,llama --depths 0,4096,8192,16384,32768,65536,131072 --max-depth llama=32768 \
        --cold-depths 32768 --out /tmp/depth.jsonl

Rows (labels as llama-bench): pp{APPEND} @ dD = TTFT of the appended turn (the new tokens read over D cached ones),
tg{OSL} @ dD = decode tok/s, `cached` = the server's own prefix-reuse report (a turn that re-read everything shows
here instead of hiding in an average); optional cold = the same conversation re-read from scratch (cache_prompt false:
the cache-miss case). Turns are real multi-turn messages (history + the assistant's reply + the new user turn, its
reasoning sent back as reasoning_content) as a coding agent sends them. The text is real prose / code (lokinfer's
docs): an MoE's expert loads depend on the routed content, so random token ids would fake the expert-cache behavior.
Method and sources: docs/server.md ("Speed at context depth").
"""
import argparse
import json
import sys
from pathlib import Path

from bench.server.concurrency import MODELS, W, engine_knobs

ROOT = Path(__file__).resolve().parents[2]
CHARS_PER_TOKEN = 3.4  # lokinfer docs on Mistral / Gemma / Llama tokenizers (only sizes the chunks; depth = usage)


def corpus() -> str:
    return "\n\n".join(p.read_text(errors="replace") for p in sorted((ROOT / "docs").rglob("*.md")))


class Conv:
    def __init__(self, eng: W.Engine, text: str):
        self.eng, self.text, self.pos = eng, text, 0
        self.msgs = [{"role": "system", "content": "You are a coding assistant. Read the notes the user sends, part by "
                                                   "part, and answer briefly."}]
        self.depth = 0  # prompt tokens of the last request + its output (the cached context)

    def chunk(self, tokens: int) -> str:
        n = int(tokens * CHARS_PER_TOKEN)
        s = self.text[self.pos:self.pos + n]
        self.pos += n
        if len(s) < n:
            raise SystemExit("corpus exhausted")
        return s

    def turn(self, tokens: int, osl: int, cold: bool = False) -> dict:
        self.msgs.append({"role": "user", "content": self.chunk(tokens) + "\n\nWhat is this part about?"})
        r = self.eng.generate(self.msgs, {}, osl, cold=cold)
        a = {"role": "assistant", "content": r["text"]}
        if r.get("reasoning"):
            a["reasoning_content"] = r["reasoning"]
        self.msgs.append(a)
        before = self.depth
        if r.get("prompt_tokens") is not None:
            self.depth = r["prompt_tokens"] + (r["n_out"] or 0)
        ttft = (r["t_first_emit"] - r["t_submit"]) / 1e6 if r["t_first_emit"] else None
        tpot = ((r["t_last_emit"] - r["t_first_emit"]) / 1e6 / (r["n_out"] - 1)
                if r["n_out"] and r["n_out"] > 1 and r["t_first_emit"] else None)
        return {"depth": before, "prompt_tokens": r.get("prompt_tokens"), "new": (r.get("prompt_tokens") or 0) - before,
                "cached": r["cached_tokens"], "ttft_ms": ttft, "tpot_ms": tpot, "n_out": r["n_out"],
                "resent": r["resent"]}

    def reread(self) -> dict:
        """The whole conversation re-read from scratch (cache_prompt false), 1 token out: the cache-miss TTFT."""
        r = self.eng.generate(self.msgs, {}, 1, cold=True)
        ttft = (r["t_first_emit"] - r["t_submit"]) / 1e6 if r["t_first_emit"] else None
        return {"prompt_tokens": r.get("prompt_tokens"), "cached": r["cached_tokens"], "ttft_ms": ttft}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--engines", default="lokinfer,llama")
    ap.add_argument("--depths", default="0,4096,8192,16384,32768")
    ap.add_argument("--max-depth", default="", help="per engine caps, e.g. llama=32768 (slow prefill engines)")
    ap.add_argument("--append", type=int, default=2048, help="tokens of the timed turn (pp label)")
    ap.add_argument("--osl", type=int, default=128, help="generated tokens of the timed turn (tg label)")
    ap.add_argument("--fill", type=int, default=16000, help="tokens per untimed fill turn")
    ap.add_argument("--cold-depths", default="", help="depths where the conversation is also re-read cold")
    ap.add_argument("--out", help="JSONL of every row")
    a = ap.parse_args()
    depths = [int(x) for x in a.depths.split(",")]
    caps = {k: int(v) for k, v in (x.split("=") for x in a.max_depth.split(",") if x)}
    colds = {int(x) for x in a.cold_depths.split(",") if x}
    text = corpus()
    sink = open(a.out, "a") if a.out else None
    table: dict = {}
    for name in a.engines.split(","):
        eng = W.Engine()
        eng.load(a.model, engine_knobs(a.model, 1)[name])
        try:
            # warm-up, untimed: one real 2k turn in a separate conversation (text from the corpus end) so the first
            # timed turn does not pay the cold load / cold expert cache (a served model is warm after its first turn)
            Conv(eng, text[-int(4 * a.append * CHARS_PER_TOKEN):]).turn(a.append, 16)
            conv = Conv(eng, text)
            for d in depths:
                if d > caps.get(name, 1 << 30):
                    break
                # untimed fill turns (1 token out) until the conversation holds ~d tokens before the timed turn
                while conv.depth < d - 512:
                    conv.turn(min(a.fill, d - conv.depth), 1)
                row = conv.turn(a.append, a.osl)
                row.update(engine=name, label_pp=f"pp{a.append} @ d{d}", label_tg=f"tg{a.osl} @ d{d}", target=d)
                if d in colds:
                    row["cold"] = conv.reread()
                table[(name, d)] = row
                print(json.dumps(row), flush=True)
                if sink:
                    sink.write(json.dumps({"model": a.model, **row}) + "\n")
                    sink.flush()
        finally:
            eng.quit()
    print("\ndepth | " + " | ".join(f"{n}: TTFT {a.append}-tok turn s, decode tok/s, cached" for n in a.engines.split(",")))
    for d in depths:
        cells = []
        for n in a.engines.split(","):
            r = table.get((n, d))
            cells.append("-" if not r else f"{r['ttft_ms'] / 1e3:.2f} s, {1000 / r['tpot_ms']:.1f} tok/s, {r['cached']}"
                         if r["ttft_ms"] and r["tpot_ms"] else "error")
        print(f"{d} | " + " | ".join(cells))


if __name__ == "__main__":
    sys.exit(main())
