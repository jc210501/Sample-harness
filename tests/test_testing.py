from __future__ import annotations

import time

import pytest

from harness import testing
from harness.testing import TestsFailed, run_pytest
from tests.conftest import write

PASSING = "def test_ok():\n    assert True\n"


def test_passing_tests_can_import_workspace_code(workspace):
    write(workspace / "calc.py", "def add(a, b):\n    return a + b\n")
    write(workspace / "tests/test_calc.py", "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    assert "1 passed" in run_pytest(workspace)


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("def test_bad():\n    assert 1 == 2\n", "assert 1 == 2"),
        (PASSING + "\ndef test_bad():\n    assert 1 == 2\n", "1 failed, 1 passed"),
        ("x = 1\n", "no tests ran"),
        ("import nothing_like_this\n", "nothing_like_this"),
        ("import pytest\n\n@pytest.mark.skip\ndef test_a():\n    pass\n", "1 skipped"),
        ("import os\nos._exit(0)\n", "exit code 0"),
    ],
)
def test_anything_but_a_real_pass_fails(workspace, code, message):
    write(workspace / "test_it.py", code)
    with pytest.raises(TestsFailed, match=message):
        run_pytest(workspace)


def test_api_keys_are_not_passed_on(workspace, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    write(workspace / "test_it.py", "import os\n\ndef test_a():\n    assert 'GROQ_API_KEY' not in os.environ\n")
    run_pytest(workspace)


def test_endless_tests_and_their_child_processes_are_stopped(workspace, monkeypatch):
    monkeypatch.setattr(testing, "TIMEOUT_SECONDS", 4)
    write(
        workspace / "test_it.py",
        "import subprocess, sys, time\n\n"
        "def test_a():\n"
        "    child = 'import time\\nwhile True:\\n    open(\"beat\", \"a\").write(\"x\"); time.sleep(0.1)'\n"
        "    subprocess.Popen([sys.executable, '-c', child])\n"
        "    time.sleep(60)\n",
    )
    with pytest.raises(TestsFailed, match="stopped after"):
        run_pytest(workspace)
    size = (workspace / "beat").stat().st_size
    time.sleep(0.6)
    assert size and (workspace / "beat").stat().st_size == size
