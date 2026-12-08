"""Step 2: transcribes every item of a run with one backend (the same audio16 PCM for all).

    .venv/bin/python tests/e2e/qwen_asr/run_backend.py BACKEND [--run NAME] [--ids=ID,ID...] [--redo]

BACKEND:
  python      the reference: transformers native Qwen3-ASR on MPS in f16, greedy, max_new_tokens 128 + 8 s, through
              models/qwen3_asr/pipeline_reference.py offline() (the processor's request for the item's context /
              language, == HF generate; S1): text, language, generated ids and the top-1 - top-2 logit margin of every
              step (the near-tie rule of the ids gate);
  python_b    the same in bf16 (the checkpoint's own precision): how far a legitimate numeric difference moves the
              text (the agreement yardstick);
  python_app  english-practice's exact code (qwen_asr_model.py, a verbatim copy of the app's
              native-server/speech_to_text/lib/qwen_asr_model.py): default-request items only, text only
              (informational: the app path == the reference);
  mac_gpu     lokinfer SpeechToText (C++: front end, encoder, prefill, decode, tokenizer, post-processing) on the
              exported model folder ~/.cache/lokinfer/models/qwen3-asr-1.7b, Mac GPU, with the item's context / language;
  ios_gpu     the WHOLE lokinfer pipeline on the iPhone (S4): the model folder loaded as an lk::text pipeline in
              LokiHost, each request a GENERATE with the 16 kHz PCM as a blob (front end, encoder, prefill, decode,
              post-processing on the phone; server feature "text_media").
Results: <run>/results/BACKEND.json (per item: text, language, tokens, ms; ms is informational only). Done items are
skipped unless --redo; --ids=a,b redoes only those. Locks: python* / mac_gpu under /tmp/lokinfer-bigmodel.lock (one big
model at a time); ios_gpu under /tmp/lokinfer-phone.lock.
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


def _language(it):
    """None = detected (the processor's / qwen-asr's convention), else the forced name."""
    lang = it.get("language", "English")
    return None if lang in ("auto", "", None) else lang


def _max_new(x):
    return int(128 + 8 * len(x) / 16000)


def python_backend(bf16: bool):
    import torch
    from models.qwen3_asr import pipeline_reference as PR
    from models.qwen3_asr import reference as R
    R.memory_guard(5.0, "qwen_asr e2e python backend")
    engine = PR.hf_engine(R.load_model(torch.bfloat16 if bf16 else torch.float16, "mps"))

    def run(x, it):
        o = PR.offline(engine, x, it.get("context", ""), _language(it))
        return {"text": o["text"], "language": o["language"], "tokens": o["tokens"],
                "margins": [round(float(m), 4) for m in o["margins"]], "prompt_tokens": len(o["prompt_ids"])}
    return run, None


def python_app_backend():
    app = _app_module()
    app.load(APP_MODEL_ID)

    def run(x, it):
        if it.get("context") or it.get("language"):
            return {"skipped": "the app path forces English with no context"}
        return {"text": app.transcribe(x.astype(np.float32).tobytes(), len(x) / 16000, "")}
    return run, None


def mac_gpu_backend():
    from lokinfer import _lokinfer as C
    stt = C.speech.SpeechToText.load(str(MODEL), "gpu")

    def run(x, it):
        out = stt.transcribe(x, keep_token_ids=True, context=it.get("context", ""),
                             language=it.get("language", "English"))
        return {"text": out.text, "language": out.language, "tokens": [t for p in out.passes for t in p.tokens],
                "passes": len(out.passes), "truncated": bool(out.truncated)}
    return run, None


def ios_gpu_backend():
    from lokinfer.remote import RemoteDevice
    from models.qwen3_asr import model as M
    if os.path.exists("/tmp/lokinfer-phone-disabled"):
        raise SystemExit("iPhone disabled by the user: " + open("/tmp/lokinfer-phone-disabled").read().strip())
    dev = RemoteDevice.connect(f"{iphone_udid()}.coredevice.local", timeout=900.0)
    print("device:", dev.state(), flush=True)
    if not dev.supports("text_media"):
        raise SystemExit("LokiHost predates audio requests (text_media): scripts/ios_deploy.sh")
    t0 = time.time()
    pid, ms = dev.load_pipeline(MODEL, ctx_size=M.MAX_CAP["iphone"], pipeline_depth=1, warmup=False,
                                progress=lambda rel, size: print(f"  upload {rel} ({size / 2**20:.0f} MiB)", flush=True))
    print(f"pipeline loaded on the phone ({time.time() - t0:.0f} s, device load {ms:.0f} ms)", flush=True)

    def run(x, it):
        if it.get("mac_only"):
            return {"skipped": "beyond the iPhone's one-pass capacity (Mac only)"}
        lang = _language(it)
        msgs = ([{"role": "system", "content": it["context"]}] if it.get("context") else []) + \
            [{"role": "user", "content": [{"type": "audio"}]}]
        r = dev.generate(pid, messages=msgs, audio=[(x, 16000, 1)],
                         assistant_prefix=f"language {lang}<asr_text>" if lang else "",
                         max_output_tokens=_max_new(x), keep_cache=False, reset=True)
        st = r.get("stats", {})
        return {"text": r["output"], "language": r["language"] or (lang or ""), "tokens": r["output_ids"],
                "finish": r.get("finish"), "device_ttft_ms": st.get("ttft_ms"), "device_tpot_ms": st.get("tpot_ms")}

    def close():
        dev.free_pipeline(pid)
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
            "python_app": python_app_backend, "mac_gpu": mac_gpu_backend, "ios_gpu": ios_gpu_backend}[backend]
    t_setup = time.time()
    infer, close = make()
    w = min((i for i in items if not i.get("context") and not i.get("language")), key=lambda i: i["seconds"])
    infer(read_audio16(run, w), w)  # warm-up (not timed)
    res["setup_s"] = round(time.time() - t_setup, 1)
    t_all = time.time()
    for n, it in enumerate(todo):
        x = read_audio16(run, it)
        t0 = time.perf_counter()
        try:
            rec = infer(x, it)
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
