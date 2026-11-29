"""lokinfer-decode / lokinfer-chat (docs/how-to-port-transformer-model.txt "CLI Tool: Decode / Chat"; details doc
I/O contract, exit codes, Ctrl+C semantics). Runs the 1B Llama model folder on the Mac GPU."""
import os
import pty
import re
import select
import signal
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
MODEL = "llama-3.2-1b-instruct"
pytestmark = pytest.mark.local_only


@pytest.fixture(scope="module", autouse=True)
def folder():
    d = Path.home() / ".cache" / "lokinfer" / "models" / MODEL
    if not (d / ".complete").exists():
        from models.llama3 import export_text
        export_text.export("1b")
    for b in ("lokinfer-decode", "lokinfer-chat"):
        if not (BUILD / b).exists():
            pytest.skip(f"{b} not built (cmake --build build)")


def _decode(*args, input=None):
    return subprocess.run([str(BUILD / "lokinfer-decode"), "-m", MODEL, *args], capture_output=True, text=True,
                          input=input, timeout=300)


def test_decode_stdout_is_only_text():
    r = _decode("-p", "What is 2+2? Answer with one word.", "--date", "26 Jul 2024", "-n", "8", "--dump-stats", "--greedy")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().lower().startswith("4") or "four" in r.stdout.lower()
    assert "[stats]" not in r.stdout and "[stats]" in r.stderr and "TTFT" in r.stderr


def test_decode_prompt_file_stdin_and_raw():
    r = _decode("--raw", "-f", "-", "-n", "4", "--ignore-eos", "--greedy", input="<|begin_of_text|>The capital of France is")
    assert r.returncode == 0 and "Paris" in r.stdout


def test_decode_dry_run_counts_tokens():
    r = _decode("-p", "Hi", "--date", "26 Jul 2024", "--dry-run")
    assert r.returncode == 0 and "[prompt] 36 tokens" in r.stderr  # details doc: the Llama 3.2 one-turn "Hi" prompt


@pytest.mark.parametrize("args", [["-p", "x", "-f", "y"], ["-p", "x", "--raw", "--system", "s"], ["--bogus"],
                                  ["-p", "x", "--pipeline-depth", "3"]])
def test_decode_invalid_arguments_exit_2(args):
    assert _decode(*args).returncode == 2


def test_chat_scripted_multi_turn_reuses_cache():
    r = subprocess.run([str(BUILD / "lokinfer-chat"), "-m", MODEL, "--greedy", "--date", "26 Jul 2024"],
                       input="What is 2+2? Answer in one word.\nAnd times 3? One word.\n", capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    turns = re.findall(r"\[turn (\d+) \| prompt (\d+) tok: cached (\d+), prefilled (\d+)", r.stderr)
    assert len(turns) == 2
    _, prompt2, cached2, pre2 = map(int, turns[1])
    assert cached2 >= int(turns[0][1]) and pre2 == prompt2 - cached2 and pre2 < 30


def _read_until(fd, pattern, timeout=120):
    buf, t0 = b"", time.time()
    while time.time() - t0 < timeout:
        r, _, _ = select.select([fd], [], [], 0.2)
        if r:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            if re.search(pattern, buf):
                return buf
    raise AssertionError(f"timed out waiting for {pattern!r}; got {buf[-500:]!r}")


def test_chat_ctrl_c_once_stops_twice_exits():
    """In a pty: a long answer, one SIGINT stops it ([interrupted], the prompt comes back), two SIGINTs at the prompt
    exit with 130."""
    pid, fd = pty.fork()
    if pid == 0:
        os.execv(str(BUILD / "lokinfer-chat"), [str(BUILD / "lokinfer-chat"), "-m", MODEL, "--greedy",
                                                 "--date", "26 Jul 2024", "--max-turn-tokens", "3000"])
    try:
        _read_until(fd, rb"> ")
        os.write(fd, b"Count from 1 to 1000, one number per line.\r")
        _read_until(fd, rb"\n1\d\r?\n")  # the answer is streaming
        os.kill(pid, signal.SIGINT)
        _read_until(fd, rb"\[interrupted\][\s\S]*finish interrupt")  # stopped at a token boundary, kept, stats line
        os.kill(pid, signal.SIGINT)
        time.sleep(0.2)
        os.kill(pid, signal.SIGINT)
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 130
    finally:
        try:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        except (ProcessLookupError, ChildProcessError):
            pass
        os.close(fd)
