"""mlx-qwen3-asr E2E worker (bench/e2e/README.md protocol, audio requests; Qwen3-ASR E2E plan S7). Runs under the MLX
venv (mlx_qwen3_asr_worker.sh). Engine: moona3k/mlx-qwen3-asr (pinned in docs/impl-notes/research-asr-e2e/s7-bench.md),
f16 weights cast from the original bf16 checkpoint, its own GPU mel (mx.fft.rfft), windowed encoder, prefill and
greedy decode. `Session.transcribe` returns text only, so the timed request mirrors its offline path
(transcribe.py: compute_features -> audio_tower -> build_prompt_tokens -> generate_with_info) step by step, with
stamps: t_submit before the mel, stage stamps after each eval'd stage, first / last non-empty decoded text.
Knob "async_eval" (default off = the released loop): queue the next step before reading the current token
(moona3k/mlx-qwen3-asr PR #32's pattern)."""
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
    from mlx_qwen3_asr import Session, __version__
    from mlx_qwen3_asr.audio import compute_features
    from mlx_qwen3_asr.generate import _build_decode_positions, _detect_repetition

    EOS = (151643, 151645)
    sess = None
    knobs = {}

    def lang_of(prefix):
        if not prefix:
            return None
        assert prefix.startswith("language ") and prefix.endswith("<asr_text>"), prefix
        return prefix[len("language "):-len("<asr_text>")]

    def context_of(messages):
        return "".join(m["content"] for m in messages if m["role"] == "system" and isinstance(m["content"], str))

    def prompt(pcm, q):
        mel, fl = compute_features(pcm)
        mx.eval(mel)
        t_feat = now_ns()
        af, _ = sess.model.audio_tower(mel.astype(mx.float16), fl)
        mx.eval(af)
        t_enc = now_ns()
        ids = sess.tokenizer.build_prompt_tokens(n_audio_tokens=af.shape[1], language=lang_of(q.get("assistant_prefix")),
                                                 context=context_of(q["messages"]))
        return ids, af, t_feat, t_enc

    def run(q):
        pcm = np.fromfile(q["audio"], dtype=np.float32)  # untimed (every engine)
        max_new = int(q["max_new"])
        t0 = now_ns()
        ids, af, t_feat, t_enc = prompt(pcm, q)
        input_ids = mx.array([ids])
        L = input_ids.shape[1]
        pos = mx.arange(L)[None, :]
        position_ids = mx.stack([pos, pos, pos], axis=1)
        cache = sess.model.create_cache(max_seq_len=L + max_new)
        logits = sess.model.prefill(input_ids=input_ids, audio_features=af, position_ids=position_ids, cache=cache)
        nxt = mx.argmax(logits.reshape(-1))
        token = int(nxt.item())
        t_pre = now_ns()
        out = [token]
        next_pos = _build_decode_positions(seq_len=L, max_new_tokens=max_new, dtype=position_ids.dtype)
        tok = sess.tokenizer
        first = last = None
        text_len = 0

        def stamp():
            nonlocal first, last, text_len
            n = len(tok.decode(out))
            if n > text_len:
                t = now_ns()
                first = first or t
                last = t
                text_len = n

        stamp()
        pending = None
        for step in range(1, max_new):
            if token in EOS or _detect_repetition(out):
                break
            if knobs.get("async_eval") and pending is not None:
                nxt = pending
            else:
                logits = sess.model.step(input_ids=mx.array([[token]]), position_ids=next_pos[:, :, step - 1:step],
                                         cache=cache, validate_input_ids=False)
                nxt = mx.argmax(logits.reshape(-1))
            if knobs.get("async_eval") and step + 1 < max_new:
                # queue step + 1 on the lazily known token (PR #32 pattern) before reading this one
                lg = sess.model.step(input_ids=nxt.reshape(1, 1), position_ids=next_pos[:, :, step:step + 1],
                                     cache=cache, validate_input_ids=False)
                pending = mx.argmax(lg.reshape(-1))
                mx.async_eval(pending)
            token = int(nxt.item())
            out.append(token)
            stamp()
        if knobs.get("async_eval") and pending is not None:
            mx.eval(pending)  # the queued step past EOS is discarded (no effect on the ids)
        t_done = now_ns()
        return {"t_submit": t0, "t_first_emit": first, "t_last_emit": last, "t_done": t_done,
                "stages": {"features": t_feat, "encoded": t_enc, "prefill_done": t_pre, "first_token": t_pre},
                "n_out": len(out), "output_ids": out, "cached_tokens": 0, "prefilled_tokens": L,
                "text": tok.decode([t for t in out if t not in EOS]),
                "finish": "stop" if out[-1] in EOS else "length"}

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
                sess = Session(knobs.get("model_repo", "Qwen/Qwen3-ASR-1.7B"), dtype=mx.float16)
                n16 = sum(1 for _, v in _flat(sess.model.parameters()) if v.dtype == mx.float16)
                n = sum(1 for _ in _flat(sess.model.parameters()))
                out = {"ok": True, "engine": "mlx-qwen3-asr", "version": f"mlx-qwen3-asr {__version__} mlx {mx.__version__}",
                       "load_ms": (time.perf_counter() - t0) * 1e3, "knobs": knobs,
                       "weights": {"n_tensors": n, "n_f16": n16}}
            elif cmd == "ids":
                pcm = np.fromfile(q["audio"], dtype=np.float32)
                ids, _, _, _ = prompt(pcm, q)
                out = {"ids": [int(i) for i in ids]}
            elif cmd == "run":
                out = run(q)
            else:
                out = {"error": f"unknown cmd {cmd}"}
        except Exception as e:  # noqa: BLE001 (protocol: errors go back on the reply line)
            import traceback
            traceback.print_exc()
            out = {"error": f"{type(e).__name__}: {e}"}
        PROTO.write(json.dumps(out) + "\n")


def _flat(tree, prefix=""):
    if isinstance(tree, dict):
        for k, v in tree.items():
            yield from _flat(v, f"{prefix}{k}.")
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            yield from _flat(v, f"{prefix}{i}.")
    else:
        yield prefix[:-1], tree


if __name__ == "__main__":
    main()
