"""Step 2: transcribes every item of a run with one backend (the same audio16 PCM for all).

    .venv/bin/python tests/e2e/qwen_asr/run_backend.py BACKEND [--run NAME] [--ids=ID,ID...] [--redo]

BACKEND:
  python    english-practice's exact path: qwen_asr_model.py (a verbatim copy of the app's
            native-server/speech_to_text/lib/qwen_asr_model.py) load("Qwen/Qwen3-ASR-1.7B-hf") + transcribe(pcm bytes,
            seconds, "") = transformers on MPS in f16, greedy, max_new_tokens 128 + 8 s, transcription_only;
  python_b  the same code with the model in bf16 (the checkpoint's own precision) instead of f16: the baseline of
            how much a legitimate numeric difference changes the text;
  mac_gpu   lokinfer SpeechToText (the C++ API: front end, encoder, prefill, decode, tokenizer, text parsing) on the
            exported model folder ~/.cache/lokinfer/models/qwen3-asr-1.7b, Mac GPU;
  ios_gpu   the same model graphs (models/qwen3_asr build_encoder / build_generate for the prefill, the decode-step graph
            token_io=True with the certified LM head for every decode step, as the model folder ships them) run on the
            iPhone through LokiHost's remote executor, the KV cache a device tensor on the phone; the greedy loop,
            features (lokinfer's log-mel) and detokenization (lokinfer's tokenizer + transcription_only) run on the Mac.
            (SpeechToText itself has no iPhone binding yet: docs/impl-notes/phase3-plan.md.)
Results: <run>/results/BACKEND.json (per item: text, ms; informational only). Done items are skipped unless --redo;
--ids=a,b redoes only those. Locks: python / python_b / mac_gpu under /tmp/lokinfer-bigmodel.lock (one big model at a
time); ios_gpu under /tmp/lokinfer-phone.lock (its Mac side holds the weights while building: take the bigmodel lock
too when nothing else runs, never the other way round).
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402

from common import HERE, ROOT, arg, iphone_udid, load_items, load_results, read_audio16, run_dir, save_results  # noqa: E402

sys.path.insert(0, str(ROOT))
MODEL = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"
APP_MODEL_ID = "Qwen/Qwen3-ASR-1.7B-hf"  # qwen_transcriber.cpp kModelId


def _app_module():
    spec = importlib.util.spec_from_file_location("qwen_asr_app_model", HERE / "qwen_asr_model.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def python_backend(bf16: bool):
    app = _app_module()
    app.load(APP_MODEL_ID)
    if bf16:
        import torch
        app._model = app._model.to(torch.bfloat16)  # reloading in bf16 would round f16 -> bf16; from the checkpoint:
        from transformers import AutoModelForMultimodalLM
        app._model = AutoModelForMultimodalLM.from_pretrained(APP_MODEL_ID, dtype=torch.bfloat16).to("mps").eval()

    def run(x):
        return {"text": app.transcribe(x.astype(np.float32).tobytes(), len(x) / 16000, "")}
    return run, None


def mac_gpu_backend():
    from lokinfer import _lokinfer as C
    stt = C.speech.SpeechToText.load(str(MODEL), "gpu")

    def run(x):
        out = stt.transcribe(x, keep_token_ids=True)
        return {"text": out.text, "tokens": [t for p in out.passes for t in p.tokens], "passes": len(out.passes),
                "truncated": bool(out.truncated)}
    return run, None


def ios_gpu_backend():
    from lokinfer import _lokinfer as C
    from lokinfer.remote import RemoteDevice
    from models.qwen3_asr import model as M
    from models.qwen3_asr import reference as R
    if os.path.exists("/tmp/lokinfer-phone-disabled"):
        raise SystemExit("iPhone disabled by the user: " + open("/tmp/lokinfer-phone-disabled").read().strip())
    tok = C.speech.Tokenizer.load(str(MODEL / "tokenizer.lktok"))
    t0 = time.time()
    sd = M.load_weights_opt()
    # the iPhone's tuned runtime options, as the exported model folder ships them (models/qwen3_asr/export.py; before
    # 2026-12-07 this backend ran the built-in defaults, so a tuned-option change was never checked end to end)
    opts = M.runtime_options("iphone-gpu")
    enc = M.build_encoder(sd, "gpu", variant="opt", options=opts)
    gen = M.build_generate(sd, "gpu", variant="opt", options=opts)
    dec = M.build_generate(sd, "gpu", variant="opt", token_io=True, options=opts)  # the shipped decode step (P11)
    del sd
    print(f"graphs built ({time.time() - t0:.0f} s)", flush=True)
    dev = RemoteDevice.connect(f"{iphone_udid()}.coredevice.local", timeout=900.0)
    print("device:", dev.state(), flush=True)
    t0 = time.time()
    emid, gmid, dmid = dev.load(enc), dev.load(gen), dev.load(dec)
    del enc, gen, dec
    print(f"models loaded on the phone ({time.time() - t0:.0f} s)", flush=True)
    live = []
    dummy = np.zeros((1, M.LM_D), np.float16)

    def run(x):
        F, feats = C.speech.log_mel(x)
        n_audio = C.speech.qwen_audio_tokens(F)
        ids = np.array(R.PREFIX + [R.AUDIO_PAD] * n_audio + R.SUFFIX, np.int64)
        max_new = int(128 + 8 * len(x) / 16000)
        cap = len(ids) + max_new
        if cap > M.MAX_CAP["iphone"]:
            raise RuntimeError(f"KV capacity {cap} > the iPhone's {M.MAX_CAP['iphone']}")
        for t in live:
            dev.free_tensor(t)
        live.clear()
        live.append(dev.alloc_tensor(np.float16, (M.LM_LAYERS, 2, cap, M.LM_KVH * M.LM_HD)))
        kv = live[0]
        audio = np.asarray(dev.run2(emid, [np.ascontiguousarray(feats), np.array([n_audio], np.int64)])[0][0])
        T = len(ids)
        for s in range(0, T, 2048):  # the caller contract (model.transcribe), chunked prefill
            e = min(T, s + 2048)
            k0, k1 = (min(max(v - M.AUDIO_START, 0), n_audio) for v in (s, e))
            rows = audio[k0:k1] if k1 > k0 else dummy
            logits = np.asarray(dev.run2(gmid, [np.ascontiguousarray(ids[s:e]), np.ascontiguousarray(rows),
                                                np.array([s], np.int64), kv])[0][0])
        toks, pos = [], T
        t = int(logits.reshape(-1).argmax())  # token 0: the prefill's last row (as SpeechToText)
        while True:
            toks.append(t)
            if t in M.EOS or len(toks) >= max_new:
                break
            # decode step = the model folder's decode.gpu graph: token in, token out (certified LM head)
            t = int(np.asarray(dev.run2(dmid, [np.array([t], np.int64), np.array([pos], np.int64), kv])[0][0]).reshape(-1)[0])
            pos += 1
        raw = tok.decode(toks, True)
        return {"text": C.speech.transcription_only(raw, True), "tokens": toks}

    def close():
        for t in live:
            dev.free_tensor(t)
        dev.free_model(dmid)
        dev.free_model(gmid)
        dev.free_model(emid)
        dev.close()
    return run, close


def main():
    argv = sys.argv[1:]
    backend = argv[0]
    run = run_dir(arg(argv, "--run"))
    redo = "--redo" in argv
    only = next((set(a.split("=", 1)[1].split(",")) for a in argv if a.startswith("--ids=")), None)
    items = load_items(run)
    res = load_results(run, backend)
    todo = [it for it in items if (only is None or it["id"] in only) and (redo or only or it["id"] not in res["items"])]
    print(f"{backend}: {len(todo)} items to run ({run})", flush=True)
    if not todo:
        return
    make = {"python": lambda: python_backend(False), "python_b": lambda: python_backend(True),
            "mac_gpu": mac_gpu_backend, "ios_gpu": ios_gpu_backend}[backend]
    t_setup = time.time()
    infer, close = make()
    infer(read_audio16(run, min(items, key=lambda i: i["seconds"])["id"]))  # warm-up (not timed)
    res["setup_s"] = round(time.time() - t_setup, 1)
    t_all = time.time()
    for n, it in enumerate(todo):
        x = read_audio16(run, it["id"])
        t0 = time.perf_counter()
        try:
            rec = infer(x)
        except Exception as e:  # report precisely, keep going
            rec = {"error": f"{type(e).__name__}: {e}"}
            print(f"  {it['id']} ERROR {e}", flush=True)
        rec["ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        res["items"][it["id"]] = rec
        if n % 10 == 9 or n == len(todo) - 1:
            save_results(run, backend, res)
            print(f"  {n + 1}/{len(todo)}  ({time.time() - t_all:.0f} s)", flush=True)
    if close is not None:
        close()
    save_results(run, backend, res)
    print(f"{backend}: done in {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
