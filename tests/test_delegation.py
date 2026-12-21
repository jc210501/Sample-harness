from __future__ import annotations

import json
import sys

import pytest

import harness.__main__ as cli
from harness.agents import AgentError, resolve_agent
from harness.capabilities import Registry
from harness.delegation import Delegator
from harness.loop import run_turn
from harness.policy import Policy
from harness.tools import register_builtin_tools
from harness.workflow import WorkflowRun, load_workflow
from tests.conftest import FakeClient, response, tool_use, write
from tests.test_workflow import said


def agent(home, name: str, allow: str, extra: str = "") -> None:
    write(home / f"agents/{name}/agent.yaml", f"id: {name}\ncapabilities:\n  allow: [{allow}]\n{extra}")
    write(home / f"agents/{name}/system.md", f"You are {name}.")


def delegate(to: str, task: str = "do it"):
    return response("tool_use", tool_use("d", "agent_delegate", {"agent": to, "task": task}))


def writes(path: str = "a.py"):
    return response("tool_use", tool_use("w", "fs_write", {"path": path, "content": "x"}))


@pytest.fixture
def team(home, make_broker):
    """`boss` may use coder (all fs tools) and reader. Returns a function that runs one turn of an agent."""
    agent(home, "boss", "fs.*, agent.delegate", "delegates: [coder, reader]\nlimits:\n  max_turns: 5\n")
    agent(home, "weak", "fs.read, agent.delegate", "delegates: [coder]\n")
    delegator = Delegator(say=lambda line: None)
    registry = Registry()
    register_builtin_tools(registry)
    registry.register(delegator.capability())
    registry.freeze()

    def _team(name, *replies, approve=True, policy=Policy()):
        client = FakeClient(list(replies))
        broker = make_broker(approve)
        broker.registry, broker.policy = registry, policy
        profile = resolve_agent(home, registry, name)
        delegator.load(home, registry, [profile])
        delegator.ready(broker, lambda provider: client)
        client.messages, client.broker = [{"role": "user", "content": "SECRET PLAN"}], broker
        client.go = lambda: run_turn(client, broker, profile, client.messages)
        return client

    _team.registry = registry
    return _team


def result(client) -> dict:
    """What the parent got back from its helper."""
    return client.messages[2]["content"][0]


def test_task_goes_down_and_only_the_answer_comes_back(team, workspace):
    client = team("boss", delegate("coder", "write a.py"), writes(), said("wrote a.py"), said("all done"))
    assert client.go() == "all done"
    assert (workspace / "a.py").exists() and result(client)["content"] == "wrote a.py"
    helper = client.requests[1]
    assert helper["messages"] == [{"role": "user", "content": "write a.py"}]
    assert helper["system"].startswith("You are coder") and "- coder:" in client.requests[0]["system"]
    assert "agent_delegate" not in [t["name"] for t in helper["tools"]]


def test_a_helper_never_has_more_tools_than_its_parent(team, workspace):
    client = team("weak", delegate("coder"), writes(), said("could not"), said("ok"))
    client.go()
    assert [t["name"] for t in client.requests[1]["tools"]] == ["fs_read"]
    assert "not granted" in client.requests[2]["messages"][-1]["content"][0]["content"]
    assert not (workspace / "a.py").exists()


def test_the_parents_policy_rules_follow_the_task(team, workspace):
    only_docs = {"agents": ["boss"], "tools": ["fs.write"], "outside": ["docs"], "decision": "deny", "reason": "docs only"}
    client = team("boss", delegate("coder"), writes("a.py"), writes("docs/a.md"), said("x"), said("y"),
                  policy=Policy((only_docs,)))
    client.go()
    assert not (workspace / "a.py").exists() and (workspace / "docs/a.md").exists()


def test_only_listed_helpers_can_be_used(team):
    client = team("weak", delegate("reader"), said("ok"))
    client.go()
    assert result(client)["is_error"] and "not one of your helpers: coder" in result(client)["content"]


def test_declining_a_helpers_action_stops_the_parent_too(team):
    client = team("boss", delegate("coder"), writes(), approve=False)
    assert "you declined" in client.go()
    assert len(client.requests) == 2


def test_an_unfinished_helper_is_an_error_for_the_parent(team):
    look = response("tool_use", tool_use("l", "fs_list", {"path": "."}))
    client = team("boss", delegate("reader"), *[look] * 5, said("ok"))  # the parent's limit of 5 applies
    client.go()
    assert result(client)["is_error"] and "did not finish" in result(client)["content"]


def test_a_failed_model_call_in_a_helper_ends_the_turn(team):
    client = team("boss", delegate("coder"))  # no reply left for the helper
    with pytest.raises(IndexError):
        client.go()


def test_the_user_sees_which_helper_is_asking_and_for_whom(team):
    asked, blocked = [], []
    client = team("boss", delegate("coder"), writes(), writes("../out.py"), said("x"), said("y"))
    client.broker.approver = lambda agent, cap, args: asked.append(agent) or True
    client.broker.on_blocked = lambda agent, *rest: blocked.append(agent)
    client.go()
    assert asked == ["coder (for boss)"] * 2 and blocked == ["coder (for boss)"]


def test_audit_says_who_asked(team, home):
    team("boss", delegate("coder"), writes(), said("x"), said("y")).go()
    events = [json.loads(line) for line in (home / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(e["agent"], e["capability"], e.get("on_behalf_of")) for e in events] == [
        ("coder", "fs.write", ["boss"]), ("boss", "agent.delegate", None)
    ]


@pytest.mark.parametrize(
    ("allow", "extra", "message"),
    [
        ("agent.delegate", "", "set together"),
        ("fs.read", "delegates: [coder]\n", "set together"),
        ("agent.delegate", "delegates: [nobody]\n", "agent not found"),
        ("agent.delegate", "delegates: [bad]\n", "itself"),
    ],
)
def test_mistakes_are_found_before_running(team, home, allow, extra, message):
    agent(home, "bad", allow, extra)
    with pytest.raises(AgentError, match=message):
        team("bad")


def test_files_written_by_a_helper_count_in_a_workflow(team, home):
    write(home / "workflows/wf.yaml", "id: wf\nstages:\n  - {id: make, type: write, agent: boss, prompt: 'do {goal}'}\n")
    client = team("boss", delegate("coder"), writes("lib/a.py"), said("x"), said("y"))
    run = WorkflowRun(load_workflow(home, team.registry, "wf"), client.broker, lambda p: client, lambda n, c: True,
                      lambda line: None)
    run.run("it")
    assert run.outputs["make"] == "- lib/a.py"


def test_bundled_lead_from_the_command_line(tmp_path, workspace, monkeypatch, capsys):
    client = FakeClient([delegate("coder", "write a.py"), writes(), said("wrote it"), said("done")])
    monkeypatch.setattr(cli, "ENV_FILE", tmp_path / "no.env")
    monkeypatch.setattr(cli, "make_client", lambda provider: client)
    real = cli.Broker
    monkeypatch.setattr(cli, "Broker", lambda reg, ws, audit, **kw: real(reg, ws, tmp_path / "audit.jsonl", **kw))
    monkeypatch.setattr(sys, "argv", ["harness", "lead", "--workspace", str(workspace)])
    answers = iter(["go", "y", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "[lead -> coder] write a.py" in out and "[coder -> lead] wrote it" in out
    assert (workspace / "a.py").exists()
