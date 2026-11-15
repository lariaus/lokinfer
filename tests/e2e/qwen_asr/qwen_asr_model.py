"""Qwen3-ASR model side of speech_to_text's Qwen engine.

Imported by qwen_transcriber.cpp's embedded interpreter: load() once, then
transcribe() per request. Audio arrives already decoded by C++ (16 kHz mono
float32 bytes), so no audio library is needed here. Runs on the repo .venv's
transformers, which has Qwen3-ASR built in; .to("mps") instead of
device_map avoids needing accelerate.
"""

import numpy as np
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

_processor = None
_model = None


def load(model_id):
    global _processor, _model
    _processor = AutoProcessor.from_pretrained(model_id)
    _model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.float16).to("mps").eval()


def transcribe(samples, seconds, prompt):
    audio = np.frombuffer(samples, dtype=np.float32).copy()
    # Empty prompt = none: exactly the request the model gets without one.
    context = {"prompt": prompt} if prompt else {}
    inputs = _processor.apply_transcription_request(audio=audio, language="English", **context).to(
        _model.device, _model.dtype
    )
    # Speech is ~2-3 tokens/s; this leaves a wide margin so a transcript is
    # never cut short.
    max_new_tokens = int(128 + 8 * seconds)
    with torch.inference_mode():
        output_ids = _model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated = output_ids[:, inputs["input_ids"].shape[1]:]
    return _processor.decode(generated, return_format="transcription_only")[0]
