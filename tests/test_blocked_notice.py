from __future__ import annotations

import pytest

from harness.__main__ import show_blocked
from harness.agents import resolve_agent
from harness.policy import Policy
from tests.conftest import write

NO_WRITES = {"agents": ["coder"], "tools": ["fs.write"], "decision": "deny", "reason": "read only today"}


@pytest.fixture
def shown(home, registry, make_broker, workspace, capsys):
    """Make one call and return the lines the user sees."""
    write(workspace / ".env", "KEY=fake")

    def _shown(agent, tool, args, policy=Policy(), approve=True):
        broker = make_broker(approve)
        broker.policy, broker.on_blocked = policy, show_blocked
        broker.invoke(resolve_agent(home, registry, agent), tool, args)
        return capsys.readouterr().out.splitlines()

    return _shown


def test_each_kind_of_block_is_shown(shown):
    call = {"path": "a.md", "content": "x"}
    assert shown("coder", "fs_write", call, Policy((NO_WRITES,))) == [
        "[blocked] coder: fs.write a.md - policy: read only today"
    ]
    assert shown("reader", "fs_write", call) == ["[blocked] reader: fs.write a.md - not granted to this agent"]
    assert shown("reader", "fs_read", {"path": ".env"}) == ["[blocked] reader: fs.read .env - .env files are blocked"]
    assert shown("reader", "fs_read", {"path": "../x"}) == ["[blocked] reader: fs.read ../x - path escapes the workspace"]


def test_other_outcomes_are_not_called_blocked(shown):
    assert shown("reader", "fs_read", {"path": "README.md"}) == []
    assert shown("reader", "fs_read", {"path": "missing.md"}) == []
    assert shown("reader", "fs_read", {"file": "README.md"}) == []
    assert shown("coder", "fs_write", {"path": "a.md", "content": "x"}, approve=False) == []


def test_model_text_cannot_fake_lines_or_crash_the_notice(shown):
    assert shown("reader", "bad\ntool", {"path": "a\n[approval needed]"}) == [
        "[blocked] reader: bad\\ntool a\\n[approval needed] - not granted to this agent"
    ]
    assert len(shown("reader", "shell", "not a dict")) == 1
