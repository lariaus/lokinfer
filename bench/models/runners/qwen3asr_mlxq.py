"""mlx-qwen3-asr (moona3k, the fastest published fp16 MLX number; docs/impl-notes/qwen3-asr-e2e-plan.md) Qwen3-ASR-1.7B
runner, f16, for the S11 Level 2 forward-pass cells (bench/l2/qwen_fwd.py). Same input file and job protocol as
qwen3asr_mlx.py (mlx-audio), run under the MLX venv:

    HF_HUB_OFFLINE=1 python -I qwen3asr_mlxq.py IN.npz JOBS_JSON

Its own modules end to end: Session("Qwen/Qwen3-ASR-1.7B", dtype=f16) (bench/e2e/workers/mlx_qwen3_asr_worker.py loads
it the same way); the encoder = model.audio_tower on the processor's features (feats_c [1, 128, 100 n] + lengths from
mask_c); prefill = model.prefill (embed + audio splice + LM, head on the last row) + argmax; decode = model.step with
MRoPE positions (its generate loop's _build_decode_positions) + argmax, the cache teacher-forced to C - 1 keys (the
clip's reference tokens) and trimmed back after each timed step. Plain MLX, mx.eval inside every timed call.
Timing protocol: qwen3asr_mlx.py's (>= 1 s warm-up, >= 7 runs, 30 runs or 2 s; median)."""
import json
import statistics
import sys
import time

import mlx.core as mx
import numpy as np
from mlx_qwen3_asr import Session
from mlx_qwen3_asr.generate import _build_decode_positions

in_path, jobs = sys.argv[1], json.loads(sys.argv[2])
D = np.load(in_path)
sess = Session("Qwen/Qwen3-ASR-1.7B", dtype=mx.float16)
model = sess.model


def timeit(fn, after=lambda: None):
    t = time.perf_counter()
    fn()
    first = time.perf_counter() - t
    after()
    slow = first > 10.0
    n_warm, warm_end = 1, time.perf_counter() + (0.0 if slow else 1.0)
    while n_warm < (1 if slow else 2) or time.perf_counter() < warm_end:
        fn()
        after()
        n_warm += 1
    ts, t0, min_runs = [], time.perf_counter(), (3 if slow else 7)
    while len(ts) < min_runs or not (len(ts) >= 30 or time.perf_counter() - t0 >= 2.0):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
        after()
    return {"median_ms": statistics.median(ts) * 1e3, "min_ms": min(ts) * 1e3, "runs": len(ts), "warmup": n_warm}


def encoder(c):
    feats = mx.array(D[f"feats_{c}"]).astype(mx.float16)
    lens = mx.array([int(D[f"mask_{c}"].sum())])
    return feats, lens


def positions(L):
    p = mx.arange(L)[None, :]
    return mx.stack([p, p, p], axis=1)


for kind, c, C in jobs:
    if kind not in ("enc", "prefill", "decode"):
        continue
    feats, lens = encoder(c)
    af, _ = model.audio_tower(feats, lens)
    mx.eval(af)
    ids = mx.array(D[f"ids_{c}"].astype(np.int32))[None]
    L = int(ids.shape[1])
    n_pad = int((D[f"ids_{c}"] == model.audio_token_id).sum())
    res = {"kind": kind, "clip": c, "T": L, "n_audio": int(af.shape[1]), "n_pad": n_pad, "impl": "mlx-qwen3-asr"}
    if n_pad != int(af.shape[1]):  # the prompt's pads must match this encoder's rows (else the splice is invalid)
        res["error"] = f"pads {n_pad} != audio rows {af.shape[1]}"
        print(json.dumps(res), flush=True)
        continue
    pos = positions(L)
    if kind == "enc":
        res.update(timeit(lambda: mx.eval(model.audio_tower(feats, lens)[0])))
    elif kind == "prefill" and C:  # S11 (2026-12-10): tail prefill at position C, model.prefill's own steps
        emb = model._embed_tokens(ids, validate_input_ids=True)
        emb = model._inject_audio_features(emb, af, ids == model.audio_token_id)
        cache = model.create_cache(max_seq_len=L + 8)
        mx.eval(model.model(inputs_embeds=emb[:, :C], position_ids=pos[:, :, :C], attention_mask=None, cache=cache))
        tail = L - C

        def tail_prefill():
            h = model.model(inputs_embeds=emb[:, C:], position_ids=pos[:, :, C:], attention_mask=None, cache=cache)
            mx.eval(mx.argmax(model.lm_head(h[:, -1:, :]).reshape(-1)))
        res.update(timeit(tail_prefill, lambda: cache.trim(tail)))
        res["context"] = C
    elif kind == "prefill":
        holder = {}

        def fresh():
            holder["cache"] = model.create_cache(max_seq_len=L + 8)
        fresh()
        res.update(timeit(lambda: mx.eval(mx.argmax(model.prefill(input_ids=ids, audio_features=af, position_ids=pos,
                                                                  cache=holder["cache"]).reshape(-1))), fresh))
    else:  # decode at context C (keys attended: C - 1 cached + the new token)
        ref = [int(t) for t in D[f"ref_{c}"]]
        n_tf = C - 1 - L
        tf = (ref * ((n_tf + 1) // len(ref) + 1))[: n_tf + 1]
        cache = model.create_cache(max_seq_len=C + 8)
        mx.eval(model.prefill(input_ids=ids, audio_features=af, position_ids=pos, cache=cache))
        dpos = _build_decode_positions(seq_len=L, max_new_tokens=n_tf + 2, dtype=pos.dtype)
        # teacher-force the cache to C - 1 keys (untimed) in batched chunks of 512 tokens (2026-12-10: one step at a
        # time took ~10 min for the 20 min clip's 4000 tokens; a batched forward writes the same cache rows)
        for i in range(0, n_tf, 512):
            j = min(n_tf, i + 512)
            emb = model._embed_tokens(mx.array([tf[i:j]]), validate_input_ids=False)
            mx.eval(model.model(inputs_embeds=emb, position_ids=dpos[:, :, i:j], attention_mask=None, cache=cache))
        assert cache.offset == C - 1, (cache.offset, C)
        nid, npos = mx.array([[tf[n_tf]]]), dpos[:, :, n_tf:n_tf + 1]
        res.update(timeit(lambda: mx.eval(mx.argmax(model.step(input_ids=nid, position_ids=npos, cache=cache,
                                                                validate_input_ids=False).reshape(-1))),
                          lambda: cache.trim(1)))
        res["context"] = C
    print(json.dumps(res), flush=True)
    mx.clear_cache()
