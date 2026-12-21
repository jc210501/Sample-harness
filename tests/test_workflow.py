from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.testing import TestsFailed
from harness.workflow import StageFailed, WorkflowError, WorkflowRun, load_workflow, review_passes
from tests.conftest import FakeClient, response, text, tool_use, write

REAL_HOME = Path(__file__).resolve().parent.parent / ".mini"


def wrote(path: str, content: str = "x") -> list:
    return [response("tool_use", tool_use("w", "fs_write", {"path": path, "content": content})), said("done")]


def said(words: str):
    return response("end_turn", text(words))


def review(score: int, *severities: str):
    problems = [{"severity": s, "file": "calc.py", "problem": f"{s} bug"} for s in severities]
    return said(json.dumps({"score": score, "problems": problems}))


@pytest.fixture
def start(registry, make_broker, monkeypatch):
    """Run a bundled workflow with scripted model replies and test results (default: tests pass)."""

    def _start(*replies, approve_writes=True, approve_plan=True, goal="a calculator", workflow="build", tests=()):
        results = iter(tests or ())

        def fake_pytest(root):
            failure = next(results, None)
            if failure:
                raise TestsFailed(failure)
            return "1 passed"

        if tests is not None:  # None: run pytest for real
            monkeypatch.setattr("harness.testing.run_pytest", fake_pytest)
        client = FakeClient(list(replies))
        shown = []

        def approve(name, content):
            shown.append((name, content))
            return approve_plan

        run = WorkflowRun(
            load_workflow(REAL_HOME, registry, workflow),
            make_broker(approve_writes),
            lambda provider: client,
            approve,
            say=lambda line: None,
        )
        client.run, client.shown, client.broker = lambda: run.run(goal), shown, run.broker
        return client

    return _start


def prompt(request: dict) -> str:
    return request["messages"][0]["content"]


def test_all_stages_pass(start, workspace):
    client = start(*wrote("plan.md", "THE PLAN"), *wrote("calc.py"), review(9, "low"))
    client.run()
    assert client.shown == [("plan.md", "THE PLAN")]
    assert (workspace / "calc.py").exists()
    build, last = prompt(client.requests[2]), prompt(client.requests[4])
    assert "THE PLAN" in build and "a calculator" in build
    assert "- calc.py" in last and "plan.md" not in last.split("judging it.")[1]
    assert [t["name"] for t in client.requests[4]["tools"]] == ["fs_list", "fs_read"]


def test_bmad_hands_each_document_to_the_next_role(start):
    client = start(
        *wrote("docs/prd.md", "THE PRD"),
        *wrote("docs/architecture.md", "THE DESIGN"),
        *wrote("docs/stories.md", "# Stories\n## S1 - add\nADD IT\n\n## S2 - divide\nDIVIDE IT"),
        *wrote("calc.py"),
        review(4, "high"),
        *wrote("calc.py"),
        review(9),
        *wrote("div.py"),
        review(9),
        workflow="bmad",
    )
    client.run()
    assert client.shown == [("docs/prd.md", "THE PRD"), ("docs/architecture.md", "THE DESIGN")]
    design, stories, build, check, fix = (prompt(client.requests[i]) for i in (2, 4, 6, 8, 9))
    assert "THE PRD" in design
    assert "THE PRD" in stories and "THE DESIGN" in stories
    assert "THE DESIGN" in build and "ADD IT" in build and "DIVIDE IT" not in build
    assert "ADD IT" in check and "- calc.py" in check
    assert "[high] calc.py: high bug" in fix  # a failed review goes back to the coder, not to the pm
    second, second_check = prompt(client.requests[12]), prompt(client.requests[14])
    assert "DIVIDE IT" in second and "ADD IT" not in second
    assert "high bug" not in second and "Score" not in second  # S1's reviews are not carried into S2
    assert "- div.py" in second_check and "- calc.py" not in second_check


def test_failed_review_sends_problems_back_then_passes(start):
    client = start(
        *wrote("plan.md"), *wrote("calc.py"), review(5, "high"), *wrote("util.py"), review(8)
    )
    client.run()
    assert "[high] calc.py: high bug" in prompt(client.requests[5])
    assert "- calc.py\n- util.py" in prompt(client.requests[7])  # the untouched file is reviewed again too


def test_failing_tests_go_back_to_build_without_asking_the_reviewer(start):
    client = start(
        *wrote("plan.md"), *wrote("calc.py"), *wrote("calc.py"), review(9), tests=["assert 1 == 2"]
    )
    client.run()
    assert "assert 1 == 2" in prompt(client.requests[4])  # the coder's second try sees the real output
    assert len(client.requests) == 7


def test_real_pytest_catches_a_bug_and_accepts_the_fix(start, workspace):
    test_file = "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    client = start(
        *wrote("plan.md"),
        wrote("calc.py", "def add(a, b):\n    return a - b\n")[0],
        *wrote("tests/test_calc.py", test_file),
        *wrote("calc.py", "def add(a, b):\n    return a + b\n"),
        review(9),
        tests=None,
    )
    client.run()
    assert "1 failed" in prompt(client.requests[5])
    audit = (client.broker.audit_path).read_text(encoding="utf-8").splitlines()
    runs = [json.loads(line) for line in audit if "tests.run" in line]
    assert [(r["agent"], r["is_error"]) for r in runs] == [("workflow", True), ("workflow", False)]


def test_stops_when_tests_keep_failing(start):
    client = start(*wrote("plan.md"), *wrote("calc.py") * 3, tests=["boom"] * 3)
    with pytest.raises(StageFailed, match="test: still failing after 3 tries"):
        client.run()


def test_declining_the_test_run_stops(start):
    client = start(*wrote("plan.md"), *wrote("calc.py"))
    client.broker.approver = lambda agent, cap, args: cap.id != "tests.run"
    with pytest.raises(StageFailed, match="you declined to run the tests"):
        client.run()


def test_stops_after_max_tries(start):
    client = start(*wrote("plan.md"), *(wrote("calc.py") + [review(3)]) * 3)
    with pytest.raises(StageFailed, match="after 3 tries"):
        client.run()


def test_gate_rule():
    assert review_passes({"score": 8, "problems": []}, 8)
    assert not review_passes({"score": 7, "problems": []}, 8)
    assert not review_passes({"score": 10, "problems": [{"severity": "high"}]}, 8)


def test_claiming_to_write_is_not_enough(start, workspace):
    write(workspace / "plan.md", "left over from an earlier run")
    with pytest.raises(StageFailed, match="no file was written"):
        start(said("I wrote plan.md!")).run()


def test_plan_must_be_the_right_file_and_not_empty(start):
    with pytest.raises(StageFailed, match="plan.md was not written"):
        start(*wrote("notes.md")).run()
    with pytest.raises(StageFailed, match="empty"):
        start(*wrote("plan.md", " \n")).run()


def test_rejecting_the_plan_stops_before_build(start):
    client = start(*wrote("plan.md"), approve_plan=False)
    with pytest.raises(StageFailed, match="did not approve"):
        client.run()
    assert len(client.requests) == 2


def test_declining_a_write_stops_even_if_an_earlier_write_worked(start, workspace):
    client = start(
        *wrote("plan.md"),
        response("tool_use", tool_use("a", "fs_write", {"path": "a.py", "content": "x"})),
        response("tool_use", tool_use("b", "fs_write", {"path": "b.py", "content": "x"})),
    )
    answers = iter([True, True, False])
    client.broker.approver = lambda agent, cap, args: next(answers)
    with pytest.raises(StageFailed, match="you declined"):
        client.run()


def test_invalid_review_is_retried_then_gives_up(start):
    before = [*wrote("plan.md"), *wrote("calc.py")]
    start(*before, said("Looks great!"), said('{"score": 99, "problems": []}'), review(9)).run()
    with pytest.raises(StageFailed, match="valid review"):
        start(*before, *[said("Looks great!")] * 3).run()


def test_text_from_a_model_is_not_expanded_as_a_placeholder(start):
    client = start(*wrote("plan.md", "use {goal} and {x}"), *wrote("calc.py"), review(9))
    client.run()
    assert "use {goal} and {x}" in prompt(client.requests[2])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("agent: reader", "agent: coder"), "must be read-only"),
        (("on_fail: make", "on_fail: check"), "earlier write stage"),
        (("{make}", "{mkae}"), "unknown placeholders"),
        (("min_score:", "minimum_score:"), "stage 2"),
        (("type: review", "type: guess"), "type must be one of"),
        (("id: check", "id: make"), "unique"),
        (("id: wf", "id: other"), "id must be"),
    ],
)
def test_bad_workflow_files_are_rejected_before_running(home, registry, change, message):
    good = (
        "id: wf\nstages:\n"
        "  - {id: make, type: write, agent: coder, prompt: 'do {goal}'}\n"
        "  - {id: check, type: review, agent: reader, prompt: 'see {make}', min_score: 8, on_fail: make, max_tries: 2}\n"
    )
    write(home / "workflows/wf.yaml", good)
    load_workflow(home, registry, "wf")
    write(home / "workflows/wf.yaml", good.replace(*change))
    with pytest.raises(WorkflowError, match=message):
        load_workflow(home, registry, "wf")
