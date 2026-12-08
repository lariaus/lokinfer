"""lokinfer as a dependency built with the Unix Makefiles generator (not only Ninja, the dev build's generator).

2026-12-08: a consumer (FetchContent, Unix Makefiles) failed to build lokinfer.metallib with "unable to open output file
.../metal/macosx/*.air: No such file or directory": Ninja creates the directories of custom-command outputs, Make does
not. cmake/LokiMetal.cmake now creates them at configure time; this builds the kernel library the same way a consumer
does (add_subdirectory = what FetchContent_MakeAvailable runs) from a clean build directory.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
def test_dependency_metallib_builds_with_makefiles(tmp_path):
    if shutil.which("cmake") is None or shutil.which("make") is None:
        pytest.skip("cmake / make not installed")
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    (consumer / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(lokinfer_consumer CXX)\n"
        f'add_subdirectory("{ROOT}" lokinfer-build)\n')
    build = tmp_path / "build"
    cfg = subprocess.run(["cmake", "-S", str(consumer), "-B", str(build), "-G", "Unix Makefiles",
                          "-DCMAKE_BUILD_TYPE=Release"], capture_output=True, text=True, timeout=300)
    assert cfg.returncode == 0, cfg.stdout[-3000:] + cfg.stderr[-3000:]
    # -j2: the kernel compile is the whole cost (~20 s on the M2 Max); a wider build has run the Mac out of memory.
    b = subprocess.run(["cmake", "--build", str(build), "--target", "lokinfer_metallib", "-j", "2"],
                       capture_output=True, text=True, timeout=900)
    assert b.returncode == 0, b.stdout[-3000:] + b.stderr[-3000:]
    assert (build / "lokinfer-build" / "lokinfer.metallib").stat().st_size > 0
