"""A Kokoro-only build (CMake LOKINFER_MODELS=kokoro, models/kernels.cmake), the way an embedding app builds it.

Builds the Kokoro-only metallib as a dependency (Unix Makefiles, debug info off), then in a fresh process each (the
metallib is chosen once per process, LOKINFER_METALLIB): the shipped Kokoro GPU model with a fixed seed must give
byte-identical audio with that metallib and with the all-models one, and a non-Kokoro GPU kernel must fail with the
error naming LOKINFER_MODELS (never a crash or a fallback).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

KOKORO = """
import sys, numpy as np
from models.kokoro import model as K, reference as R
c = R.load_case("real28")
m = K.build(K.fold_weights(R.load_model()), gpu=True)
a = m(np.concatenate([[0], c["ids"], [0]]).astype(np.int64), c["ref_s"], np.float32(c["speed"]), 7).numpy()
open(sys.argv[1], "wb").write(a.tobytes())
"""

NON_KOKORO = """
import numpy as np, lokinfer as lk
from lokinfer.ops import f16_gpu as G
q, s = np.zeros((2, 64), np.uint8), np.zeros((2, 1), np.float16)
t = [lk.TensorType(lk.u8, [2, 64]), lk.TensorType(lk.f16, [2, 1]), lk.TensorType(lk.f16, [2, 1])]
try:
    f = lk.compile(lambda q_, s_, b_: lk.ops.to_cpu(G.dequant_q8_f16_gpu(lk.ops.to_gpu(q_), lk.ops.to_gpu(s_),
                                                                         lk.ops.to_gpu(b_))), input_types=t)
    f(q, s, s)
except Exception as e:
    print("ERROR:", e)
"""


def _run(code, metallib, *args):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    if metallib:
        env["LOKINFER_METALLIB"] = str(metallib)
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=600)


@pytest.mark.slow
def test_kokoro_only_build(tmp_path):
    pytest.importorskip("kokoro")
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    (consumer / "CMakeLists.txt").write_text(
        f'cmake_minimum_required(VERSION 3.28)\nproject(c CXX)\nadd_subdirectory("{ROOT}" lokinfer-build)\n')
    build = tmp_path / "build"
    cfg = subprocess.run(["cmake", "-S", consumer, "-B", build, "-G", "Unix Makefiles", "-DCMAKE_BUILD_TYPE=Release",
                          "-DLOKINFER_MODELS=kokoro", "-DLOKINFER_BUILD_TEXT=OFF", "-DLOKINFER_BUILD_SPEECH=OFF",
                          "-DLOKINFER_BUILD_REMOTE=OFF", "-DLOKI_METAL_DEBUG_INFO=OFF"],
                         capture_output=True, text=True, timeout=300)
    assert cfg.returncode == 0, cfg.stdout[-3000:] + cfg.stderr[-3000:]
    b = subprocess.run(["cmake", "--build", build, "--target", "lokinfer_metallib", "-j", "2"],
                       capture_output=True, text=True, timeout=900)
    assert b.returncode == 0, b.stdout[-3000:] + b.stderr[-3000:]
    lib = build / "lokinfer-build" / "lokinfer.metallib"
    assert lib.stat().st_size < 3 << 20, f"Kokoro-only metallib {lib.stat().st_size} bytes"  # all models: ~17 MB

    full, sub = tmp_path / "full.f32", tmp_path / "sub.f32"
    for out, ml in ((full, None), (sub, lib)):
        r = _run(KOKORO, ml, out)
        assert r.returncode == 0, r.stderr[-3000:]
    assert sub.stat().st_size > 0 and full.read_bytes() == sub.read_bytes(), "Kokoro audio differs from all-models build"

    r = _run(NON_KOKORO, lib)
    assert "missing GPU kernel function" in r.stdout and "LOKINFER_MODELS=kokoro" in r.stdout, r.stdout + r.stderr
