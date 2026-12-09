"""mlx-audio (Python) E2E worker (bench/e2e/README.md protocol, audio requests; Qwen3-ASR E2E plan S7). Runs under the
MLX venv (mlx_audio_worker.sh). Engine: Blaizzy / Neywa-Labs mlx-audio (pinned version in the venv), Qwen3-ASR STT
model loaded from the f16 model dir in mlx-audio's key layout (<baselines>/models/qwen3-asr-mlx-f16: lokinfer's f16
values). The timed request mirrors `Qwen3ASRModel.stream_generate` step by step (it yields tokens only and drops EOS):
_preprocess_audio (HF WhisperFeatureExtractor, numpy on the CPU) -> _build_prompt -> get_audio_features (eval) ->
_build_inputs_embeds (eval) -> mlx_audio.lm.generate.generate_step (chunked prefill 2048, its own async decode
pipeline) until EOS. Context goes through its `system_prompt`, which mlx-audio renders as "{context}\\n" (one more
newline than the reference's template): the ids gate rejects context scenarios for this engine, by design."""
import json
import os
import sys
import time

PROTO = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)


def now_ns() -> int:
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)


def main():
    import mlx.core as mx
    import numpy as np
    from importlib.metadata import version
    from mlx_audio.lm.generate import generate_step
    from mlx_audio.stt.utils import load_model

    model = None
    knobs = {}

    def lang_of(prefix):
        if not prefix:
            return None
        return prefix[len("language "):-len("<asr_text>")]

    def ctx_of(messages):
        c = "".join(m["content"] for m in messages if m["role"] == "system" and isinstance(m["content"], str))
        return c or None

    def run(q, ids_only=False):
        pcm = np.fromfile(q["audio"], dtype=np.float32)  # untimed (every engine)
        lang, ctx = lang_of(q.get("assistant_prefix")), ctx_of(q["messages"])
        t0 = now_ns()
        feats, mask, n_audio = model._preprocess_audio(pcm)
        mx.eval(feats)
        t_feat = now_ns()
        input_ids = model._build_prompt(n_audio, lang, ctx)
        if ids_only:
            return {"ids": [int(x) for x in np.array(input_ids).reshape(-1)]}
        af = model.get_audio_features(feats, mask)
        mx.eval(af)
        t_enc = now_ns()
        emb = model._build_inputs_embeds(input_ids, af)
        mx.eval(emb)
        eos = model._eos_token_ids()
        tok = model._tokenizer
        out, first, last, t_pre, text_len = [], None, None, None, 0
        for token, _ in generate_step(prompt=input_ids[0], input_embeddings=emb[0], model=getattr(model, "_model", model),
                                      max_tokens=int(q["max_new"]),
                                      prefill_step_size=int(knobs.get("prefill_step_size", 2048))):
            t = int(token)
            t_pre = t_pre or now_ns()
            out.append(t)  # EOS included in the ids (the reference's end with it)
            if t in eos:
                break
            n = len(tok.decode(out, skip_special_tokens=True))
            if n > text_len:
                s = now_ns()
                first = first or s
                last = s
                text_len = n
        t_done = now_ns()
        return {"t_submit": t0, "t_first_emit": first, "t_last_emit": last, "t_done": t_done,
                "stages": {"features": t_feat, "encoded": t_enc, "prefill_done": t_pre, "first_token": t_pre},
                "n_out": len(out), "output_ids": out, "cached_tokens": 0, "prefilled_tokens": int(input_ids.shape[1]),
                "text": tok.decode([t for t in out if t not in eos], skip_special_tokens=True),
                "finish": "stop" if out and out[-1] in eos else "length"}

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            q = json.loads(line)
            cmd = q["cmd"]
            if cmd == "quit":
                break
            if cmd == "load":
                t0 = time.perf_counter()
                knobs = {k: v for k, v in (q.get("knobs") or {}).items() if not k.startswith("_")}
                md = knobs["model_dir"]
                if "{baselines}" in md:  # machine-local checkout (scripts/lk-config baselines_dir)
                    import subprocess
                    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
                    base = subprocess.run([os.path.join(root, "scripts", "lk-config"), "baselines_dir"],
                                          capture_output=True, text=True, check=True).stdout.strip()
                    md = md.replace("{baselines}", base)
                model = load_model(os.path.expanduser(md))
                out = {"ok": True, "engine": "mlx-audio",
                       "version": f"mlx-audio {version('mlx-audio')} (mlx {mx.__version__})",
                       "load_ms": (time.perf_counter() - t0) * 1e3, "knobs": knobs}
            elif cmd == "ids":
                out = run(q, ids_only=True)
            elif cmd == "run":
                out = run(q)
            else:
                out = {"error": f"unknown cmd {cmd}"}
        except Exception as e:  # noqa: BLE001 (protocol: errors go back on the reply line)
            import traceback
            traceback.print_exc()
            out = {"error": f"{type(e).__name__}: {e}"}
        PROTO.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
