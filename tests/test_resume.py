from __future__ import annotations

import sys

import groq
import httpx
import pytest

import harness.__main__ as cli
from harness.runs import RunLog
from harness.workflow import StageFailed, WorkflowError, WorkflowRun, load_workflow
from tests.conftest import FakeClient, write
from tests.test_workflow import prompt, review, wrote

WORKFLOW = """id: wf
stages:
  - {id: plan, type: write, agent: coder, must_write: plan.md, approval: true, prompt: "plan {goal}"}
  - {id: make, type: write, agent: coder, prompt: "make {plan} fix {check}"}
  - {id: check, type: review, agent: reader, prompt: "check {make}", min_score: 8, on_fail: make, max_tries: 2}
"""


class Client(FakeClient):
    """Like FakeClient, but a scripted exception is raised instead of returned."""

    def _create(self, **kwargs):
        reply = super()._create(**kwargs)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def rate_limit() -> groq.RateLimitError:
    request = httpx.Request("POST", "https://example.test")
    return groq.RateLimitError("slow down", response=httpx.Response(429, request=request), body=None)


@pytest.fixture
def session(home, registry, make_broker):
    """Each call is a new process as far as the harness can tell: only the log is shared."""
    write(home / "workflows/wf.yaml", WORKFLOW)

    def _session(*replies, resume=False, approve=True):
        client = Client(list(replies))
        said_lines = []
        run = WorkflowRun(
            load_workflow(home, registry, "wf"), make_broker(True), lambda p: client,
            lambda name, content: approve, said_lines.append, runs_dir=home / "runs",
        )
        client.said = said_lines
        if resume:
            run.load_saved()
            client.go = run.resume
        else:
            client.go = lambda: run.run("a calculator")
        return client

    return _session


@pytest.mark.parametrize("failure", [rate_limit(), KeyboardInterrupt()])
def test_resume_skips_passed_stages(session, failure):
    with pytest.raises(type(failure)):
        session(*wrote("plan.md", "THE PLAN"), failure).go()
    second = session(*wrote("calc.py"), review(9), resume=True)
    second.go()
    assert len(second.requests) == 3 and "make THE PLAN" in prompt(second.requests[0])
    with pytest.raises(WorkflowError, match="already finished"):
        session(resume=True)


def test_files_from_a_half_done_stage_are_still_reviewed(session):
    first = session(*wrote("plan.md"), wrote("a.py")[0], rate_limit())
    with pytest.raises(groq.RateLimitError):
        first.go()
    second = session(*wrote("b.py"), review(9), resume=True)
    second.go()
    assert "- a.py\n- b.py" in prompt(second.requests[2])


def test_failed_reviews_and_problems_are_remembered(session):
    with pytest.raises(groq.RateLimitError):
        session(*wrote("plan.md"), *wrote("a.py"), review(3, "high"), rate_limit()).go()
    second = session(*wrote("a.py"), review(3), resume=True)
    with pytest.raises(StageFailed, match="after 2 tries"):  # the first failure still counts
        second.go()
    assert "[high]" in prompt(second.requests[0])
    session(*wrote("a.py"), review(9), resume=True).go()  # one more fix and review per resume


def test_rejected_plan_is_written_again(session):
    with pytest.raises(StageFailed, match="did not approve"):
        session(*wrote("plan.md", "BAD"), approve=False).go()
    second = session(*wrote("plan.md", "GOOD"), *wrote("a.py"), review(9), resume=True)
    second.go()
    assert "make GOOD" in prompt(second.requests[2])


def test_edited_document_is_reported_and_the_approved_text_is_used(session, workspace):
    with pytest.raises(groq.RateLimitError):
        session(*wrote("plan.md", "APPROVED"), rate_limit()).go()
    write(workspace / "plan.md", "SNEAKY")
    second = session(*wrote("a.py"), review(9), resume=True)
    second.go()
    assert any("plan.md was changed" in line for line in second.said)
    assert "APPROVED" in prompt(second.requests[0]) and "SNEAKY" not in prompt(second.requests[0])


def test_changed_workflow_is_refused_but_a_changed_agent_is_not(session, home):
    with pytest.raises(groq.RateLimitError):
        session(*wrote("plan.md"), rate_limit()).go()
    agent = home / "agents/coder/agent.yaml"
    write(agent, agent.read_text(encoding="utf-8") + "model: another-model\n")
    assert session(resume=True)
    write(home / "workflows/wf.yaml", WORKFLOW.replace("min_score: 8", "min_score: 1"))
    with pytest.raises(WorkflowError, match="has changed"):
        session(resume=True)


def test_nothing_to_resume(session):
    with pytest.raises(WorkflowError, match="no saved run"):
        session(resume=True)


def test_half_written_last_line_is_ignored_then_removed(session, home):
    with pytest.raises(groq.RateLimitError):
        session(*wrote("plan.md"), rate_limit()).go()
    (path,) = (home / "runs").iterdir()
    path.write_bytes(path.read_bytes() + b'{"type": "stage_pas')
    session(*wrote("a.py"), review(9), resume=True).go()
    assert RunLog(path).events()[-1] == {"type": "finished"}


def test_command_line_stop_then_resume(home, workspace, monkeypatch, capsys):
    write(home / "workflows/wf.yaml", WORKFLOW)
    monkeypatch.setattr(cli, "CONFIG_HOME", home)
    monkeypatch.setattr(cli, "load_dotenv", lambda path: None)
    monkeypatch.setattr("builtins.input", lambda text="": "y")

    def harness(*args, replies=()):
        monkeypatch.setattr(cli, "make_client", lambda provider: Client(list(replies)))
        monkeypatch.setattr(sys, "argv", ["harness", "--workflow", "wf", "--workspace", str(workspace), *args])
        monkeypatch.setattr(sys.stdout, "reconfigure", lambda **k: None, raising=False)
        monkeypatch.setattr(sys.stderr, "reconfigure", lambda **k: None, raising=False)
        code = cli.main()
        out = capsys.readouterr()
        return code, out.out + out.err

    code, out = harness("--goal", "x", replies=[*wrote("plan.md"), rate_limit()])
    assert code == 1 and "429" in out and "--resume" in out
    code, out = harness("--resume", replies=[*wrote("a.py"), review(9)])
    assert code == 0 and "already passed: plan" in out and "every gate passed" in out
    code, out = harness("--resume")
    assert code == 2 and "already finished" in out
