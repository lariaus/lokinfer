"""Performance results store for the dashboard (docs/perf-dashboard.md).

One JSON file, `perf/results.json`, holds the latest measurement per entry. An entry is keyed by
(section, model, device, case, impl); recording it again overwrites only that entry, so any bench can update
what it just ran without re-running everything else.

    from perfdb import record, machine_state
    record("Kokoro-82M", "Mac CPU", "rand510", "lokinfer fused", 1064.2, state=machine_state())

Values are milliseconds per call (E2E, one forward pass; lower is better) unless `unit` says otherwise.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "perf" / "results.json"

# Chart metadata: case order on the X axis and a one-line description per chart group.
DEFAULT_META = {
    "models": {
        "Qwen3-ASR-1.7B": {
            "cases": ["enc 2s", "enc 5s", "enc 10s", "enc 30s", "enc 60s", "enc 111s", "enc 300s", "enc 1200s", "prefill 2s", "prefill 5s", "prefill 10s", "prefill 30s", "prefill 60s", "prefill 111s", "prefill 300s", "prefill 1200s", "decode 2s", "decode 5s", "decode 10s", "decode 30s", "decode 60s", "decode 111s", "decode 300s", "decode 1200s", "e2e 5s", "e2e 30s", "e2e 111s", "e2e 300s", "e2e 1200s", "e2e 30min"],
            "description": "speech -> text, f16 on every device (lokinfer and every baseline; f32 only inside norms, softmax, RoPE tables and accumulators). Real read speech (LibriSpeech test-clean, clips of ~2 s to 20 min; the CPUs stop at 5 min clips: the 1200 s / 30 min cases are GPU-only). enc = audio encoder (mel features -> audio embeddings); prefill = the whole prompt (18 + 13 tokens per second of audio) through the LM, chunks of <= 2048; decode = one token at the clip's final context (prompt + its transcript); e2e = encoder + prefill + the full greedy transcription (model time only). 1200s (one 20 min pass) and 30min (two caller-split passes) are Mac only. Phase 1: measured, not yet optimized (docs/models/qwen3-asr.md).",
        },
        "Qwen3-ASR-1.7B speech-to-text": {
            "cases": ["2s", "5s", "10s", "30s", "60s", "111s", "300s", "1200s"],
            "description": "end to end, warm (phase 3, docs/speech-to-text.md): float32 16 kHz PCM in memory -> text in a process with the model loaded: features + encoder + prefill + greedy decode + detokenize + transcription_only (English, max_new_tokens = 128 + 8 s, one pass up to 20 min), f16. lokinfer = SpeechToText (C++); transformers MPS = the reference path (processor + generate + decode); mlx-audio = its own pipeline (Python). Clips: the Qwen3-ASR LibriSpeech clips (bench/speech/bench_e2e.py)",
        },
        "Llama-3.1-8B-Instruct": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=16384", "prefill 256", "prefill 1024", "prefill 48@1202", "prefill 2048@2048", "prefill 2048@4096", "prefill 2048@6144", "decode C=384", "decode C=1280", "decode C=1536", "decode C=2176", "decode C=8320"],
            "description": "LLM forward pass, f16 weights and compute (the bf16 checkpoint rounded to f16; every baseline f16 too). prefill T = a T-token prompt at position 0 in one call, last-row logits; decode C=n = one token at context n (the KV cache holds n tokens). llama.cpp: llama-bench (pp T; tg 16 at depth n, per token). Mac GPU (the 8B is the Mac target; docs/impl-notes/llama3-f16-port-plan.md)",
        },
        "Llama-3.2-1B-Instruct": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=8192", "prefill 256", "prefill 1024", "prefill 48@1199", "prefill 2048@2048", "prefill 2048@4096", "prefill 2048@6144", "decode C=384", "decode C=1280", "decode C=1536", "decode C=2176", "decode C=8320"],
            "description": "LLM forward pass, f16 (as Llama-3.1-8B-Instruct's cases). The iPhone target (iPhone GPU); Mac GPU as a reference point",
        },
        "Llama-3.2-1B-Instruct f16 MegaKernel": {
            "cases": ["decode C=128", "decode C=384", "decode C=1024", "decode C=1280", "decode C=1536", "decode C=2176", "decode C=4096", "decode C=8192", "decode C=8320"],
            "description": "experimental (docs/megakernels/): the Llama-3.2-1B-Instruct f16 decode step as ONE persistent megakernel dispatch on the iPhone GPU (embedding, 16 layers, final norm and the certified LM head; same bits as the per-op graph), decode only: one token-in / token-out step at context C on a synthetic KV cache. Reference: lokinfer's per-op decode graph, A/B in the same LokiHost session (bench/megakernels/ab_mk_iphone.py, device-timed RUN2, rotated rounds)",
        },
        "Llama-3.1-8B-Instruct-8bit": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=16384"],
            "description": "LLM forward pass, MLX 8-bit affine weights (mlx-community/Meta-Llama-3.1-8B-Instruct-8bit: uint8 + f16 scale / bias per 64-weight group, embedding and head quantized), f16 activations; cases as Llama-3.1-8B-Instruct. Baselines: MLX on the same checkpoint, llama.cpp Q8_0 (same 8.5 bits / weight, symmetric blocks of 32). Mac GPU target (docs/impl-notes/llama3-q8-port-plan.md)",
        },
        "Llama-3.2-3B-Instruct-8bit": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=8192"],
            "description": "LLM forward pass, MLX 8-bit affine weights (mlx-community/Llama-3.2-3B-Instruct-8bit, tied head), as Llama-3.1-8B-Instruct-8bit's cases. The iPhone target (iPhone GPU)",
        },
        "Llama-3.1-8B-Instruct-4bit": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=16384"],
            "description": "LLM forward pass, MLX 4-bit affine weights (mlx-community/Meta-Llama-3.1-8B-Instruct-4bit: 4-bit values + f16 scale / bias per 64-weight group = 4.5 bits / weight, embedding and head quantized), f16 activations; cases as the 8-bit model. Baselines: MLX on the same checkpoint, llama.cpp Q4_0 (same 4.5 bits / weight, symmetric blocks of 32). Mac GPU target (docs/impl-notes/llama3-q4-port-plan.md)",
        },
        "Llama-3.2-3B-Instruct-4bit": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=8192"],
            "description": "LLM forward pass, MLX 4-bit affine weights (mlx-community/Llama-3.2-3B-Instruct-4bit, tied head), as Llama-3.1-8B-Instruct-4bit's cases. The iPhone target (iPhone GPU)",
        },
        "Llama-3.1-8B-Instruct-Q8_0": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=16384"],
            "description": "LLM forward pass, llama.cpp GGUF Q8_0 weights (bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Meta-Llama-3.1-8B-Instruct-Q8_0.gguf: int8 + one f16 scale per 32-weight block = 8.5 bits / weight, embedding and head quantized; norms F32), f16 activations; cases as Llama-3.1-8B-Instruct. Baselines on the same file: llama.cpp; MLX on the same weights where it loads them. Mac GPU target (docs/impl-notes/llama3-gguf-port-plan.md)",
        },
        "Llama-3.2-3B-Instruct-Q8_0": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=8192"],
            "description": "LLM forward pass, llama.cpp GGUF Q8_0 weights (bartowski/Llama-3.2-3B-Instruct-GGUF Llama-3.2-3B-Instruct-Q8_0.gguf, tied head), as Llama-3.1-8B-Instruct-Q8_0's cases. The iPhone target (iPhone GPU)",
        },
        "Gemma-4-31B-it-QAT-Q4_0": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=16384"],
            "description": "LLM forward pass, Gemma 4 31B instruct (QAT), unsloth/gemma-4-31B-it-qat-GGUF gemma-4-31B-it-qat-UD-Q4_K_XL.gguf: every matrix Q4_0 (4-bit values + one f16 scale per 32-weight block = 4.5 bits / weight; the tied embedding / LM head too), norms F32; f16 activations. 60 layers (50 sliding-window: head dim 256, 16 KV heads, window 1024; 10 global: head dim 512, 4 KV heads, K = V projection), GeGLU 21504, vocab 262144, logit soft-cap 30. prefill T = a T-token prompt at position 0 in one call, last-row logits; decode C=n = one token at context n. Baselines on the same weights: llama.cpp (master) on the file, MLX (mlx-lm) on its exact affine 4-bit group-32 conversion (bench/models/gguf_q40_to_mlx.py). Mac GPU target (docs/impl-notes/gemma4-31b-port-plan.md)",
        },
        "Gemma-4-26B-A4B-it-QAT-Q4_0": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=16384"],
            "description": "LLM forward pass, Gemma 4 26B-A4B instruct (QAT, mixture of experts), unsloth/gemma-4-26B-A4B-it-qat-GGUF gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf (14.2 GB): every matrix Q4_0 (4.5 bits / weight; the tied embedding / LM head and the stacked experts too), norms and router F32; f16 activations. 30 layers (25 sliding-window: head dim 256, 8 KV heads, window 1024; 5 global: head dim 512, 2 KV heads, K = V projection), each with a dense GeGLU MLP 2112 plus a MoE block (128 experts of GeGLU 704, top-8 softmax router on the residual, per-expert scale), hidden 2816, vocab 262144, logit soft-cap 30. prefill T = a T-token prompt at position 0 in one call, last-row logits; decode C=n = one token at context n. Baselines on the same weights: llama.cpp (master) on the file, MLX (mlx-lm) on its exact affine 4-bit group-32 conversion (bench/models/gguf_q40_to_mlx.py gemma4moe). Mac GPU target (docs/impl-notes/gemma4-26b-port-plan.md)",
        },
        "Qwen3.8-27B-UD-Q5_K_M": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=16384"],
            "description": "LLM forward pass, Qwen3.8 27B (text decoder of Qwen/Qwen3.8-27B), unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q5_K_M.gguf (19.87 GB): a per-matrix mix of Q5_K (5.5 bits / weight), Q6_K (6.56), Q4_K, Q8_0, IQ4_XS, IQ4_NL; untied Q6_K head; norm gains and Gated DeltaNet scalars F32; f16 activations. 64 layers: 48 Gated DeltaNet (16 key / 48 value heads of 128, causal conv 4, f32 state 128 x 128 per value head) + 16 gated full attention (24 query / 4 KV heads of 256, partial RoPE 64 dims, sigmoid output gate), SwiGLU 17408, vocab 248320. prefill T = a T-token prompt at position 0 in one call, last-row logits; decode C=n = one token at context n (only the 16 attention layers grow with n). Baselines: llama.cpp (master) on the file itself; MLX (mlx-lm) on a conversion with the same bits per matrix (docs/baselines.md). Mac GPU target (docs/impl-notes/qwen38-27b-port-plan.md)",
        },
        "Llama-3.1-8B-Instruct-Q4_K_M": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=16384"],
            "description": "LLM forward pass, llama.cpp GGUF Q4_K_M weights (bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf: per tensor Q4_K (4.5 bits / weight) or Q6_K (6.56; attn_v / ffn_down in 16 layers, the LM head), embedding Q4_K; norms F32), f16 activations; cases as Llama-3.1-8B-Instruct. Baselines: llama.cpp on the same file (the only framework running K-quants); MLX 4-bit (another quantization, 4.5 bits / weight) as a cross-format reference. Mac GPU target (docs/impl-notes/llama3-gguf-port-plan.md)",
        },
        "Llama-3.2-3B-Instruct-Q4_K_M": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=8192"],
            "description": "LLM forward pass, llama.cpp GGUF Q4_K_M weights (bartowski/Llama-3.2-3B-Instruct-GGUF Llama-3.2-3B-Instruct-Q4_K_M.gguf, tied Q6_K embedding / head), as Llama-3.1-8B-Instruct-Q4_K_M's cases. The iPhone target (iPhone GPU)",
        },
        "Llama-3.2-3B-Instruct-MXFP8": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=8192"],
            "description": "LLM forward pass, MLX microscaling FP8 weights (mlx-community/Llama-3.2-3B-Instruct-bf16 converted with mlx_lm.convert -q --q-mode mxfp8: blocks of 32 FP8 E4M3 values, one E8M0 scale), as the 3B Q8_0 / Q4_K_M cases. iPhone only (iPhone GPU)",
        },
        "Llama-3.2-3B-Instruct-MXFP4": {
            "cases": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024", "decode C=4096", "decode C=8192"],
            "description": "LLM forward pass, MLX microscaling FP4 weights (mlx-community/Llama-3.2-3B-Instruct-bf16 converted with mlx_lm.convert -q --q-mode mxfp4: blocks of 32 FP4 E2M1 values, one E8M0 scale), as the 3B Q8_0 / Q4_K_M cases. iPhone only (iPhone GPU)",
        },
        "NemoChonk-Nano-95B-A7B-MXFP4 (8 blocks)": {
            "cases": ["prefill 512", "prefill 1024", "prefill 1024@1024", "prefill 1024@3072", "decode C=128", "decode C=1024", "decode C=4000"],
            "description": "Level 2 forward pass of Mistral 5 Nano (ggml-org NemoChonk-Nano-95B-A7B-Preview MXFP4 GGUF) cut to its first 8 blocks + head (bench/models/mn5_truncate_gguf.py, 9.3 GB: 2 GDP + dense FFN, 2 GDP, 2 DSA + MoE, 2 GDP + MoE blocks; 512 MXFP4 experts per MoE block, 10 used per token), so every expert of the kept blocks sits in GPU memory on both sides (no SSD streaming: that is Level 3). prefill T = a T-token prompt at position 0, last-row logits; prefill T@P = a T-token chunk over P cached tokens; decode C=n = one token at context n. Reference: llama.cpp (llama-bench, -ngl 99 -fa 1, best ubatch of 512 / 1024 / 2048) on the same file. Mac GPU (docs/impl-notes/mn5-port-plan.md, bench/models/bench_mn5.py)",
        },
        "wav2vec2-base-960h": {
            "cases": ["1s", "5s", "10s", "20s", "30s"],
            "description": "mono 16 kHz waveform -> frame-level CTC logits + f32 log-probs [T, 32] (Wav2Vec2ForCTC, one forward pass, one attention context; T = 49 / 249 / 499 / 999 / 1499 frames). Real speech segments of the length a forced aligner feeds (one segment <= 30 s). Mac GPU, f16 compute with f32 statistics and f32 outputs (lokinfer); each baseline at its fastest supported precision.",
        },
        "Kokoro-82M": {
            "cases": ['word', 'real28', 'app47f', 'app47m', 'app59f', 'app59m', 'app71f', 'app71m', 's6f', 's6m', 's9f', 's9m', 'real117', 's20f', 's28f', 'rand510'],
            "description": "ids + style + speed -> audio, one forward pass. appNN{f,m} = real sentences at the p5/median/p95 token length (T = 47/59/71, 3-5 s) of the app's TTS workload, in the app's two voices (f = af_heart, m = am_echo); s6/s9{f,m} = 6 s / 8 s sentences; s20f = a 20 s paragraph; s28f = a real-text near-max chunk (T = 487, 26 s); word = one-word edge (T = 9); real28 / real117 = older short / long cases; rand510 = max context with random ids",
        },
        "MNIST MLP": {
            "cases": ["B=1", "B=64", "B=1024"],
            "description": "784-256-10 MLP forward, batch B",
        },
    },
    "devices": ["Mac CPU", "Mac GPU", "iPhone CPU", "iPhone GPU"],
}


def machine_state() -> dict:
    """This Mac's power state: Low Power Mode, AC/battery, thermal warning (benchmarks must record it)."""
    pm = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
    batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    therm = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    lpm = any(line.split()[:2] == ["lowpowermode", "1"] for line in pm.splitlines())
    warn = [line.strip() for line in therm.splitlines() if line.strip() and not line.startswith("Note:")]
    return {"low_power_mode": lpm, "power": "AC" if "AC Power" in batt else "battery",
            "thermal": "; ".join(warn) or "nominal", "load1": round(os.getloadavg()[0], 2)}


def load() -> dict:
    if DB.exists():
        return json.loads(DB.read_text())
    return {"meta": DEFAULT_META, "entries": []}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)  # atomic: the dashboard never reads a half-written file


def _sync_meta(db: dict) -> None:
    """DEFAULT_META's per-model metadata (cases, description) into the db's meta on every save: a model added to
    DEFAULT_META after results.json existed used to be missing from the results page's meta (2026-11-19: every Llama
    model since the f16 port showed without its description / case order). DEFAULT_META wins; extra models stay."""
    meta = db.setdefault("meta", {})
    for sec, models in DEFAULT_META.items():
        if isinstance(models, dict):
            meta.setdefault(sec, {}).update(models)
        elif sec not in meta:
            meta[sec] = models


def _save(db: dict) -> None:
    _sync_meta(db)
    _write_json(DB, db)
    _write_json(DB.with_name("summary.json"), summary(db))  # derived data, always rewritten with the results
    write_results_md()


def write_results_md() -> None:
    """Regenerate docs/results/*.md (the markdown versions of the result pages, rendered by the pages' own code:
    scripts/results_md.js) after every recorded save, so the committed files are never edited by hand. Needs Node; a
    machine without it prints a warning and leaves the files for the next save that has it."""
    import shutil

    node = shutil.which("node")
    if not node:
        print("perfdb: node not found: docs/results/*.md not regenerated (run node scripts/results_md.js)")
        return
    script = Path(__file__).resolve().parent.parent / "scripts" / "results_md.js"
    r = subprocess.run([node, str(script)], capture_output=True, text=True)
    if r.returncode:
        print(f"perfdb: scripts/results_md.js failed ({r.returncode}): {r.stderr.strip()[-500:]}")


def _wins(entries: list) -> dict:
    """{"won", "total"} over model x device x case configurations with a lokinfer number and at least one baseline;
    lokinfer is #1 there when its best variant is at least as fast as the best baseline (targets excluded)."""
    by: dict = {}
    for e in entries:
        if e["impl"] == "target":
            continue
        r = by.setdefault((e["section"], e["model"], e["device"], e["case"]), [float("inf"), float("inf")])
        i = 0 if e["impl"].startswith("lokinfer") else 1
        r[i] = min(r[i], e["value"])
    both = [r for r in by.values() if r[0] != float("inf") and r[1] != float("inf")]
    return {"won": sum(1 for lk, base in both if lk <= base), "total": len(both)}


def summary(db: dict) -> dict:
    """perf/summary.json (the dashboard pages read it; rewritten on every save): lokinfer's wins in total, per device,
    per (section, model), and each (model, device) card's newest measured_at."""
    entries = db.get("entries", [])
    devices = list(dict.fromkeys(list((db.get("meta") or {}).get("devices") or
                                      ["Mac CPU", "Mac GPU", "iPhone CPU", "iPhone GPU"]) + [e["device"] for e in entries]))
    models = list(dict.fromkeys((e["section"], e["model"]) for e in entries))
    updated: dict = {}
    for e in entries:
        k = f'{e["model"]}|{e["device"]}'
        if e.get("measured_at", "") > updated.get(k, ""):
            updated[k] = e["measured_at"]
    return {
        "measurements": len(entries),
        "last_update": max((e.get("measured_at", "") for e in entries), default=""),
        "total": _wins(entries),
        "devices": [{"device": d, **_wins([e for e in entries if e["device"] == d])} for d in devices],
        "models": [{"section": s, "model": m, **_wins([e for e in entries if e["section"] == s and e["model"] == m])}
                   for s, m in models],
        "card_updated": updated,  # "model|device" -> newest measured_at
        "configs": _configs(db, devices),
    }


def _status(lk: float | None, ref: float | None) -> str:
    """The dashboard's colour code for one configuration: best (lokinfer at least as fast as the best baseline), near
    (within 10 %), slow (more than 10 % slower), missing (a baseline but no lokinfer number), none (no baseline)."""
    if lk is None:
        return "missing" if ref is not None else "none"
    if ref is None:
        return "none"
    r = ref / lk
    return "best" if r >= 1 else "near" if r >= 1 / 1.1 else "slow"


def _configs(db: dict, devices: list) -> dict:
    """Per model: one row per device x case (device order, then the model's case order): lokinfer's best value and
    variant, the best baseline ("reference") and its implementation, speedup = ref / lokinfer - 1 (+ = lokinfer
    faster), status (colour code)."""
    entries = db.get("entries", [])
    meta = (db.get("meta") or {})
    out: dict = {}
    for model in dict.fromkeys(e["model"] for e in entries):
        order = ((meta.get("models") or {}).get(model) or {}).get("cases") or []
        rows = []
        mine = [e for e in entries if e["model"] == model and e["impl"] != "target"]
        cases = sorted(dict.fromkeys(e["case"] for e in mine),
                       key=lambda c: (order.index(c) if c in order else len(order), c))
        for d in devices:
            for c in cases:
                es = [e for e in mine if e["device"] == d and e["case"] == c]
                if not es:
                    continue
                lk = min((e for e in es if e["impl"].startswith("lokinfer")), key=lambda e: e["value"], default=None)
                ref = min((e for e in es if not e["impl"].startswith("lokinfer")), key=lambda e: e["value"], default=None)
                rows.append({
                    "device": d, "case": c, "unit": es[0].get("unit", "ms"),
                    "lokinfer": lk["value"] if lk else None, "lokinfer_impl": lk["impl"] if lk else None,
                    "reference": ref["value"] if ref else None, "reference_impl": ref["impl"] if ref else None,
                    "speedup_pct": round((ref["value"] / lk["value"] - 1) * 100, 1) if lk and ref else None,
                    "status": _status(lk["value"] if lk else None, ref["value"] if ref else None),
                })
        out[model] = rows
    return out


_THROTTLED = ("fair", "serious", "critical")
_THERMAL_RANK = {"nominal": 0, "fair": 1, "serious": 2, "critical": 3}


def record(model: str, device: str, case: str, impl: str, value: float, **kw) -> bool:
    """See _record. Serialized across processes (flock): load -> edit -> save is not atomic, and Mac + iPhone chains
    record in parallel (2026-11-29, full test step 3)."""
    import fcntl
    with open("/tmp/lokinfer-perfdb.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            return _record(model, device, case, impl, value, **kw)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _record(model: str, device: str, case: str, impl: str, value: float, *, section: str = "models",
            unit: str = "ms", state: dict | None = None, notes: str | None = None,
            measured_at: str | None = None) -> bool:
    """Insert or overwrite one entry. A measurement taken while the device was thermally throttled never replaces a
    *faster* one taken at "nominal" (a hot iPhone is 25-40 % slower; 2026-11-01 a hot sweep overwrote good rows). A
    throttled measurement that is faster than the nominal one does replace it: throttling only slows a run down, so it
    is still a valid (conservative) number, and keeping the old one would hide a real improvement. Returns whether the
    entry was written."""
    cool = os.environ.get("LOKINFER_BENCH_COOL_S", "")
    if cool and float(cool) > 0:  # the A/B cool-down protocol (bench_qwen3asr_baselines.timeit), stated in the row
        notes = (notes + "; " if notes else "") + f"idle cool-down {cool} s before each case (LOKINFER_BENCH_COOL_S)"
    db = load()
    key = (section, model, device, case, impl)
    old = next((e for e in db["entries"]
                if (e["section"], e["model"], e["device"], e["case"], e["impl"]) == key), None)
    new_th = (state or {}).get("thermal")
    # ranked: a measurement never replaces a faster one taken at a cooler state (2026-11-14: an e2e 300 s run that
    # ended "serious" replaced a faster one that ended "fair"; only nominal entries were protected before)
    old_th = (old.get("state") or {}).get("thermal") if old else None
    if (old and new_th in _THROTTLED and old_th in _THERMAL_RANK and new_th in _THERMAL_RANK
            and _THERMAL_RANK[old_th] < _THERMAL_RANK[new_th] and float(value) >= old["value"]):
        print(f"perfdb: kept the {old_th} entry for {model} / {device} / {case} / {impl} "
              f"(new measurement was at thermal {new_th})")
        return False
    # Low Power Mode throttles CPU / GPU like heat does (2026-11-06: a "nominal"-thermal iPhone run in Low Power Mode
    # overwrote faster full-power rows): an LPM measurement never replaces a faster non-LPM one.
    if (old and not (old.get("state") or {}).get("low_power_mode") and (state or {}).get("low_power_mode")
            and float(value) >= old["value"]):
        print(f"perfdb: kept the full-power entry for {model} / {device} / {case} / {impl} (new one: Low Power Mode)")
        return False
    # A Mac on battery caps sustained GPU load (2026-11-09: enc 30 s 52 ms in 5-run bursts, 63-68 ms over the full
    # protocol, thermal "nominal" throughout): a battery measurement never replaces a faster one taken on AC.
    if (old and (old.get("state") or {}).get("power") != "battery" and (state or {}).get("power") == "battery"
            and float(value) >= old["value"]):
        print(f"perfdb: kept the AC-power entry for {model} / {device} / {case} / {impl} (new one: on battery)")
        return False
    entry = {"section": section, "model": model, "device": device, "case": case, "impl": impl,
             "value": round(float(value), 4), "unit": unit,
             "measured_at": measured_at or _dt.datetime.now().isoformat(timespec="seconds")}
    if state is not None:
        entry["state"] = state
    if notes:
        entry["notes"] = notes
    db["entries"] = [e for e in db["entries"]
                     if (e["section"], e["model"], e["device"], e["case"], e["impl"]) != key] + [entry]
    db.setdefault("meta", DEFAULT_META)
    _save(db)
    _warn_goal(db, model, device, case)
    return True


GOAL_MODELS = ("Kokoro-82M", "GPT-2 124M")  # docs/todo.md "Goals": lokinfer #1 in every configuration, never regress


def _warn_goal(db: dict, model: str, device: str, case: str) -> None:
    """Loud warning when a goal model's configuration is no longer won by lokinfer (tests/perf/test_dashboard_goals.py
    fails on it too)."""
    if model not in GOAL_MODELS:
        return
    rows = [e for e in db["entries"] if (e["model"], e["device"], e["case"]) == (model, device, case)
            and e["impl"] != "target"]
    lk = [e for e in rows if e["impl"].startswith("lokinfer")]
    base = [e for e in rows if not e["impl"].startswith("lokinfer")]
    if lk and base:
        best_lk, best_b = min(lk, key=lambda e: e["value"]), min(base, key=lambda e: e["value"])
        if best_lk["value"] > best_b["value"]:
            print(f"!!! GOAL REGRESSION: {model} / {device} / {case}: lokinfer {best_lk['value']:.3f} ms > "
                  f"{best_b['impl']} {best_b['value']:.3f} ms (docs/todo.md Goals: #1 everywhere)")


def remove(model: str, device: str | None = None, case: str | None = None, impl: str | None = None,
           section: str = "models") -> int:
    """Delete matching entries (None = any); returns how many were removed."""
    db = load()
    keep = [e for e in db["entries"] if not (
        e["section"] == section and e["model"] == model and device in (None, e["device"])
        and case in (None, e["case"]) and impl in (None, e["impl"]))]
    n = len(db["entries"]) - len(keep)
    db["entries"] = keep
    _save(db)
    return n


if __name__ == "__main__":  # `python bench/perfdb.py`: rewrite perf/summary.json from perf/results.json
    _save(load())
    print(f"wrote {DB.with_name('summary.json')}")
