"""Runs a workspace's tests with one fixed command. This is not a sandbox: the tests can do what you can."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

TIMEOUT_SECONDS = 60
MAX_OUTPUT_CHARS = 4000  # the end is kept: that is where pytest puts its summary
COMMAND = (sys.executable, "-m", "pytest", "-q", "--tb=short", "--color=no", "-p", "no:cacheprovider", "--rootdir=.")
# Everything else is left out, above all the API keys the harness itself holds.
_ENV_NAMES = ("PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR", "LANG")


class TestsFailed(RuntimeError):
    __test__ = False  # tells pytest this is not a test class


def run_pytest(root: Path) -> str:
    """Return pytest's output if at least one test passed and none failed; otherwise raise TestsFailed."""
    env = {name: os.environ[name] for name in _ENV_NAMES if name in os.environ}
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    # A file, not a pipe: a process the tests leave behind could hold a pipe open for ever.
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            COMMAND,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
        )
        try:
            code = process.wait(timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            if process.poll() is None:  # timed out, or you pressed Ctrl+C
                _kill_tree(process)
        log.seek(0)
        output = log.read().decode("utf-8", errors="replace")
    output = "".join(c for c in output if c == "\n" or c.isprintable()).strip()[-MAX_OUTPUT_CHARS:]

    if code is None:
        raise TestsFailed(f"stopped after {TIMEOUT_SECONDS} seconds\n{output}")
    # Exit code 0 alone is not enough: every test may have been skipped, or the process ended early.
    if code != 0 or not re.search(r"\b[1-9]\d* passed\b", output.rsplit("\n", 1)[-1]):
        raise TestsFailed(f"no passing test run (exit code {code})\n{output}")
    return output


def _kill_tree(process: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()
