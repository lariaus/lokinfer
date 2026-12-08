"""Phase 3 F7: the C++ model cache (src/speech/model_store.cpp, download.mm): convert from the HF checkpoint ==
models/qwen3_asr/export.py byte for byte, folder reuse, offline errors, resumable sha256-checked downloads."""
import hashlib
import json
import http.server
import os
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lokinfer import _lokinfer as C  # noqa: E402

S = C.speech
EXPORTED = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"


def _snapshot():
    from models.qwen3_asr import reference as R
    p = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-ASR-1.7B-hf" / "snapshots" / R.HF_REV
    if not (p / "model.safetensors").exists():
        pytest.skip("no HF snapshot")
    return p


@pytest.mark.slow
def test_convert_matches_python_export(tmp_path):
    snap = _snapshot()
    if not (EXPORTED / "manifest.json").exists():
        pytest.skip("no Python export to compare with")
    out = tmp_path / "m"
    S.model_convert("qwen3-asr-1.7b", str(snap / "model.safetensors"), str(snap / "tokenizer.json"), str(out))
    for f in ("tokenizer.lktok", "encoder.gpu.skel", "generate.gpu.skel", "encoder.cpu.skel", "generate.cpu.skel",
              "chat_template.jinja", "e2e_options.json"):
        assert (out / f).read_bytes() == (EXPORTED / f).read_bytes(), f
    # S3: the same lokinfer-text/1 manifest (text keys, graph aliases, recipe) as the Python export
    assert json.loads((out / "manifest.json").read_text()) == json.loads((EXPORTED / "manifest.json").read_text())
    assert sorted(os.listdir(out / "blobs")) == sorted(os.listdir(EXPORTED / "blobs"))
    # the converter checks every blob's sha256 against the package; spot-check two by content here
    for b in sorted(os.listdir(out / "blobs"))[:2]:
        assert hashlib.sha256((out / "blobs" / b).read_bytes()).hexdigest() == b
    assert (out / ".complete").exists()


def test_ensure_reuses_a_complete_folder(tmp_path):
    if not (EXPORTED / ".complete").exists():
        pytest.skip("no complete model folder")
    assert S.model_ensure("qwen3-asr-1.7b", str(EXPORTED.parent.parent), True) == str(EXPORTED)


def test_ensure_offline_without_sources_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    with pytest.raises(RuntimeError, match="offline"):
        S.model_ensure("qwen3-asr-1.7b", str(tmp_path / "cache"), True)
    with pytest.raises(RuntimeError, match="unknown model"):
        S.model_ensure("whisper-xl", str(tmp_path / "cache"), True)


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    payload = os.urandom(300_000)
    honor_range = True

    def do_GET(self):  # noqa: N802
        data, start = self.payload, 0
        rng = self.headers.get("Range")
        if rng and self.honor_range:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        self.wfile.write(data[start:])

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/f"
    srv.shutdown()


@pytest.mark.parametrize("honor_range", [True, False])
def test_download_resumes_or_restarts(tmp_path, server, honor_range):
    _RangeHandler.honor_range = honor_range
    data = _RangeHandler.payload
    sha = hashlib.sha256(data).hexdigest()
    dest = tmp_path / "f.bin"
    (tmp_path / "f.bin.part").write_bytes(data[:123_457])  # an interrupted earlier download
    S.download_file(server, str(dest), len(data), sha)
    assert dest.read_bytes() == data and not (tmp_path / "f.bin.part").exists()


def test_download_rejects_a_bad_hash(tmp_path, server):
    _RangeHandler.honor_range = True
    data = _RangeHandler.payload
    with pytest.raises(RuntimeError, match="sha256"):
        S.download_file(server, str(tmp_path / "g"), len(data), "0" * 64)
    assert not (tmp_path / "g").exists() and not (tmp_path / "g.part").exists()
