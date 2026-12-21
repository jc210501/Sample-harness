from __future__ import annotations

import os

import pytest

import harness.__main__ as cli
from harness.agents import resolve_agent
from harness.broker import Broker
from tests.conftest import FakeClient, response, text, tool_use, write


@pytest.fixture
def invoke(home, registry, workspace):
    """An approve-everything broker, so only the block itself can stop a call."""
    write(workspace / ".env", "KEY=fake")
    write(workspace / "app/.env.local", "KEY=fake")
    write(workspace / "harness/broker.py", "original")
    broker = Broker(
        registry, workspace, home / "audit.jsonl", approver=lambda agent, c, a: True, protected=(workspace / "harness",)
    )
    profile = resolve_agent(home, registry, "coder")
    return lambda tool, **args: broker.invoke(profile, tool, args)


ENV_PATHS = [".env", "./x/../.env", "app/.env.local", ".ENV", ".env.", ".env ", ".env::$DATA", ".env/x", "new/.env"]
HARNESS_PATHS = ["harness/broker.py", "HARNESS/broker.py", "harness./broker.py", "harness/new.py", "x/../harness/broker.py"]


@pytest.mark.parametrize("path", ENV_PATHS + HARNESS_PATHS)
def test_blocked_for_read_and_write(invoke, workspace, path):
    for out, err in (invoke("fs_read", path=path), invoke("fs_write", path=path, content="changed")):
        assert err and "blocked" in out
    assert (workspace / ".env").read_text() == "KEY=fake"
    assert (workspace / "harness/broker.py").read_text() == "original"


def test_absolute_paths_and_listing_are_blocked(invoke, workspace):
    assert "blocked" in invoke("fs_read", path=str(workspace / ".env"))[0]
    assert "blocked" in invoke("fs_list", path="harness")[0]


def test_link_to_env_is_blocked(invoke, workspace):
    try:
        os.symlink(workspace / ".env", workspace / "notes.txt")
    except OSError:
        pytest.skip("symlinks need extra rights on this machine")
    assert "blocked" in invoke("fs_read", path="notes.txt")[0]


@pytest.mark.parametrize("path", [".env.example", "environment.py", ".envrc", "harness_notes.md", "sub/harness/a.py"])
def test_similar_names_still_work(invoke, path):
    assert not invoke("fs_write", path=path, content="ok")[1]
    assert invoke("fs_read", path=path) == ("ok", False)


def test_cli_protects_its_own_code_and_config(home, monkeypatch, capsys):
    client = FakeClient([
        response("tool_use", tool_use("a", "fs_read", {"path": "harness/broker.py"}),
                 tool_use("b", "fs_read", {"path": ".mini/agents/coder/agent.yaml"})),
        response("end_turn", text("done")),
    ])
    root = cli.PACKAGE_DIR.parent
    monkeypatch.setattr(cli, "make_client", lambda provider: client)
    monkeypatch.setattr(cli, "ENV_FILE", home / "no.env")
    monkeypatch.setattr("sys.argv", ["harness", "reader", "--workspace", str(root)])
    monkeypatch.setattr(cli, "Broker", lambda reg, ws, audit, **kw: Broker(reg, ws, home / "audit.jsonl", **kw))
    lines = iter(["go", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert cli.main() == 0
    assert ["blocked" in r["content"] for r in client.requests[1]["messages"][-1]["content"]] == [True, True]
