from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from harness.agents import resolve_agent
from harness.policy import PolicyError, load_policy
from harness.workflow import StageFailed, WorkflowRun, load_workflow
from tests.conftest import FakeClient, write
from tests.test_workflow import wrote

REAL_HOME = Path(__file__).resolve().parent.parent / ".mini"


@pytest.fixture
def call(home, registry, make_broker):
    """Make one tool call under the given rules. Returns (text, is_error, was the user asked?)."""

    def _call(rules: str, agent: str, tool: str, config: Path = home, **args):
        if config == home:
            write(home / "policy.yaml", "rules:\n" + rules)
        broker, asked = make_broker(), []
        broker.policy = load_policy(config, registry)
        broker.approver = lambda agent, cap, a: asked.append(cap.id) or True
        text, is_error = broker.invoke(resolve_agent(config, registry, agent), tool, args)
        return text, is_error, bool(asked)

    return _call


def rule(decision: str, extra: str = "", agents: str = "coder", tools: str = "fs.write") -> str:
    return f"  - {{agents: ['{agents}'], tools: ['{tools}'], decision: {decision}, reason: because{extra}}}\n"


@pytest.mark.parametrize("agent", ["pm", "architect"])
def test_bundled_rules_keep_document_roles_in_docs(call, workspace, agent):
    text, is_error, asked = call("", agent, "fs_write", REAL_HOME, path="app.py", content="x")
    assert is_error and not asked and "only in docs/" in text and not (workspace / "app.py").exists()
    assert call("", agent, "fs_write", REAL_HOME, path="docs/prd.md", content="x")[1:] == (False, True)


def test_bundled_rules_leave_the_coder_free_except_in_git(call):
    assert call("", "coder", "fs_write", REAL_HOME, path="app.py", content="x")[1:] == (False, True)
    assert call("", "coder", "fs_write", REAL_HOME, path=".git/hooks/pre-commit", content="x")[1:] == (True, False)


@pytest.mark.parametrize("path", ["docs/../app.py", "docs2/a.md", "DOCS/../docs/../a", "docs.md"])
def test_paths_that_only_look_like_the_folder_are_denied(call, path):
    assert call(rule("deny", ", outside: [docs]"), "coder", "fs_write", path=path, content="x")[1:] == (True, False)


@pytest.mark.skipif(os.name != "nt", reason="Windows path rules")
@pytest.mark.parametrize("path", [".GIT/config", ".git./config", ".git\\config", "a/../.git/config"])
def test_other_spellings_of_a_denied_folder_are_denied(call, path):
    assert call(rule("deny", ", inside: [.git]"), "coder", "fs_write", path=path, content="x")[1:] == (True, False)


def test_a_link_cannot_dodge_a_rule(call, workspace):
    (workspace / "docs").mkdir()
    (workspace / "src").mkdir()
    if os.name == "nt":  # a junction: unlike a symlink, it needs no extra rights
        import _winapi

        _winapi.CreateJunction(str(workspace / "src"), str(workspace / "docs/link"))
    else:
        (workspace / "docs/link").symlink_to(workspace / "src", target_is_directory=True)
    args = {"path": "docs/link/a.py", "content": "x"}
    assert call(rule("deny", ", outside: [docs]"), "coder", "fs_write", **args)[1:] == (True, False)
    assert call(rule("deny", ", inside: [src]"), "coder", "fs_write", **args)[1:] == (True, False)


@pytest.mark.parametrize("rules", [rule("ask") + rule("deny"), rule("deny") + rule("ask")])
def test_deny_wins_in_any_order(call, rules):
    assert call(rules, "coder", "fs_write", path="a", content="x")[1:] == (True, False)


def test_ask_makes_a_free_tool_need_approval(call):
    assert call(rule("ask", tools="fs.read"), "coder", "fs_read", path="README.md") == ("hello world", False, True)


def test_rules_apply_only_to_their_agents(call):
    assert call(rule("deny", agents="reader", tools="fs.*"), "coder", "fs_read", path="README.md")[1] is False


def test_denials_are_audited(call, home):
    call(rule("deny"), "coder", "fs_write", path="a", content="x")
    assert json.loads((home / "audit.jsonl").read_text(encoding="utf-8"))["decision"] == "deny"


@pytest.mark.parametrize(
    ("rules", "message"),
    [
        (rule("allow"), "allow"),
        (rule("deny", agents="codr"), "no agent matches 'codr'"),
        (rule("deny", tools="fs.wirte"), "no tool matches"),
        (rule("deny", ", outsde: [docs]"), "outsde"),
        (rule("deny", ", inside: [a], outside: [b]"), "rules/0"),
        (rule("deny", ", inside: [../x]"), "plain path"),
        (rule("deny", ", inside: ['*.py']"), "plain path"),
        (rule("deny", ", inside: [docs]", tools="*"), "has no path"),
        ("  - [", "policy.yaml"),
    ],
)
def test_mistakes_in_the_file_are_errors(home, registry, rules, message):
    write(home / "policy.yaml", "rules:\n" + rules)
    with pytest.raises(PolicyError) as error:
        load_policy(home, registry)
    assert message in str(error.value)


def test_no_file_means_defaults_but_an_empty_file_is_an_error(home, registry):
    assert load_policy(home, registry).rules == ()
    write(home / "policy.yaml", "")
    with pytest.raises(PolicyError):
        load_policy(home, registry)


def test_a_denied_test_stage_stops_instead_of_blaming_the_code(home, registry, make_broker):
    write(home / "policy.yaml", "rules:\n" + rule("deny", agents="workflow", tools="tests.run"))
    broker = make_broker(True)
    broker.policy = load_policy(home, registry)
    client = FakeClient([*wrote("plan.md"), *wrote("calc.py")])
    run = WorkflowRun(
        load_workflow(REAL_HOME, registry, "build"), broker, lambda p: client, lambda n, c: True, lambda line: None
    )
    with pytest.raises(StageFailed, match="test: Denied by policy"):
        run.run("x")
