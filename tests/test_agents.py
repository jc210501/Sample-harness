from __future__ import annotations

import pytest

from harness.agents import AgentError, resolve_agent
from tests.conftest import write


def test_wildcard_grant_expands_to_registered_tools(home, registry):
    profile = resolve_agent(home, registry, "coder")
    assert profile.capabilities == {"fs.list", "fs.read", "fs.write"}


def test_deny_is_subtracted_from_allow(home, registry):
    write(home / "agents/coder/agent.yaml", "id: coder\ncapabilities:\n  allow: ['fs.*']\n  deny: [fs.write]\n")
    assert resolve_agent(home, registry, "coder").capabilities == {"fs.list", "fs.read"}


def test_skill_instructions_are_added_to_system_prompt(home, registry):
    system = resolve_agent(home, registry, "coder").system
    assert system.startswith("You are coder.")
    assert '<skill id="style">' in system and "Use type hints." in system


def test_skill_cannot_add_power(home, registry):
    write(home / "skills/style/SKILL.md", "---\nrequires: [fs.write]\n---\nWrite things.")
    write(home / "agents/reader/agent.yaml", "id: reader\ncapabilities:\n  allow: [fs.read]\nskills: [style]\n")
    with pytest.raises(AgentError, match="ungranted"):
        resolve_agent(home, registry, "reader")


def test_typo_in_exact_grant_is_an_error(home, registry):
    write(home / "agents/reader/agent.yaml", "id: reader\ncapabilities:\n  allow: [fs.reed]\n")
    with pytest.raises(AgentError, match="not registered"):
        resolve_agent(home, registry, "reader")


def test_unknown_agent_is_an_error(home, registry):
    with pytest.raises(AgentError, match="not found"):
        resolve_agent(home, registry, "nobody")


def test_out_of_range_max_turns_is_rejected(home, registry):
    write(home / "agents/reader/agent.yaml", "id: reader\nlimits:\n  max_turns: 0\n")
    with pytest.raises(AgentError, match="max_turns"):
        resolve_agent(home, registry, "reader")
