"""transformers E2E worker for audio models (bench/e2e/README.md protocol; Qwen3-ASR E2E plan S7): the reference path,
transformers native Qwen3-ASR on MPS in f16 (english-practice's engine), greedy `model.generate`. Timed span: from
`t_submit` (stamped before the processor: features inside) to the post-processed text. `t_first_emit` / `t_last_emit`:
a streamer stamps the first / last non-empty decoded text, as the other engines' workers."""
import json
import os
import sys
import time
from pathlib import Path

PROTO = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def now_ns() -> int:
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)


def main():
    import numpy as np
    import torch
    from transformers.generation.streamers import BaseStreamer

    from models.qwen3_asr import pipeline_reference as PR
    from models.qwen3_asr import reference as R

    model = None
    tok = R.processor().tokenizer

    class Stamps(BaseStreamer):
        """put() gets the prompt once, then each new token: stamp the first / last time decoded text grows."""
        def __init__(self):
            self.ids, self.first, self.last, self.prompt_seen, self.text_len = [], None, None, False, 0

        def put(self, value):
            if not self.prompt_seen:
                self.prompt_seen = True
                return
            self.ids += [int(t) for t in value.reshape(-1).tolist()]
            n = len(tok.decode(self.ids, skip_special_tokens=True))
            if n > self.text_len:
                t = now_ns()
                self.first = self.first or t
                self.last, self.text_len = t, n

        def end(self):
            pass

    def request(q):
        msgs = q["messages"]
        context = next((m["content"] for m in msgs if m["role"] == "system"), "")
        pre = q.get("assistant_prefix", "")
        lang = pre[len("language "):-len("<asr_text>")] if pre.startswith("language ") else None
        return context, lang

    def pcm(path):
        return np.fromfile(path, "<f4")

    for line in sys.stdin:
        q = json.loads(line)
        try:
            cmd = q["cmd"]
            if cmd == "quit":
                return
            if cmd == "load":
                t0 = time.perf_counter()
                R.memory_guard(5.0, "transformers ASR worker")
                model = R.load_model(torch.float16, "mps")
                import transformers
                out = {"ok": True, "engine": "transformers", "version": f"transformers {transformers.__version__} "
                       f"torch {torch.__version__} (MPS f16)", "knobs": q.get("knobs", {}),
                       "load_ms": (time.perf_counter() - t0) * 1e3}
            elif cmd == "ids":
                context, lang = request(q)
                out = {"ids": [int(i) for i in PR.prepare(pcm(q["audio"]), context, lang).ids]}
            elif cmd == "run":
                x = pcm(q["audio"])
                context, lang = request(q)
                st = Stamps()
                t_submit = now_ns()
                prep = PR.prepare(x, context, lang)  # the processor: features + placeholders
                ids = torch.from_numpy(prep.ids).unsqueeze(0).to("mps")
                inputs = {k: v.to("mps", torch.float16) if v.is_floating_point() else v.to("mps")
                          for k, v in prep.hf.items()}
                t_features = now_ns()
                with torch.inference_mode():
                    gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **inputs,
                                         max_new_tokens=int(q["max_new"]), do_sample=False, streamer=st)
                outs = [int(t) for t in gen[0, ids.shape[1]:].tolist()]
                raw = tok.decode(outs, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                language, text = PR.parse(raw, lang)
                t_done = now_ns()
                out = {"t_submit": t_submit, "t_first_emit": st.first, "t_last_emit": st.last, "t_done": t_done,
                       "stages": {"features": t_features}, "n_out": len(outs), "output_ids": outs,
                       "cached_tokens": None, "prefilled_tokens": len(prep.ids), "text": text, "language": language,
                       "finish": "eos" if outs and outs[-1] in R.EOS else "length"}
            else:
                out = {"error": f"unknown cmd {cmd}"}
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            out = {"error": f"{type(e).__name__}: {e}"}
        PROTO.write(json.dumps(out) + "\n")
        PROTO.flush()


if __name__ == "__main__":
    main()
