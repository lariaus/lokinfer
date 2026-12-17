"""Qwen3.8 27B UD-Q5_K_M: file locations and model constants (numpy / torch free: shared by the torch reference, the
fold and the MLX converter, which runs in the MLX venv)."""
from __future__ import annotations

import os

REPO, FILE = "unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q5_K_M.gguf"
REVISION = "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"
CONFIG_REPO, CONFIG_REVISION = "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"  # config + tokenizer
LOCAL_DIR = os.path.expanduser(os.environ.get("LOKINFER_QWEN38_DIR", "~/i/lokinfer-baselines/models/qwen38"))
LAYERS = 64


def is_attention(i: int) -> bool:
    return (i + 1) % 4 == 0


def path() -> str:
    p = os.path.join(LOCAL_DIR, FILE)
    if os.path.exists(p):
        return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, FILE, revision=REVISION, local_dir=LOCAL_DIR)


def snapshot() -> str:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub import snapshot_download
    return snapshot_download(CONFIG_REPO, revision=CONFIG_REVISION,
                             allow_patterns=["config.json", "tokenizer*", "chat_template.jinja", "generation_config.json",
                                             "merges.txt", "vocab.json"])
