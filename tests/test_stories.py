from __future__ import annotations

import pytest

from harness.workflow import StageFailed, WorkflowError, WorkflowRun, load_workflow, split_items
from tests.conftest import FakeClient, write
from tests.test_workflow import prompt, review, said, wrote

STORIES = "# Stories\nintro\n## S1 - one\nFIRST\n### Criteria\n- a\n\n## S2 - two\nSECOND\n"
WORKFLOW = """id: wf
stages:
  - {id: plan, type: write, agent: coder, must_write: s.md, split: true, prompt: "plan {goal}"}
  - {id: make, for_each: plan, type: write, agent: coder, prompt: "make {item} fix {check}"}
  - {id: check, for_each: plan, type: review, agent: reader, prompt: "check {item} {make}", min_score: 8,
     on_fail: make, max_tries: 2}
"""
AFTER = '  - {id: docs, type: write, agent: coder, prompt: "describe {plan}"}\n'


@pytest.fixture
def session(home, registry, make_broker):
    def _session(*replies, resume=False, workflow=WORKFLOW):
        write(home / "workflows/wf.yaml", workflow)
        client, lines = FakeClient(list(replies)), []
        run = WorkflowRun(load_workflow(home, registry, "wf"), make_broker(True), lambda p: client,
                          lambda n, c: True, lines.append, runs_dir=home / "runs")
        client.lines = lines
        if resume:
            run.load_saved()
        client.go = run.resume if resume else lambda: run.run("it")
        return client

    return _session


def test_split_items():
    assert [(i, t.splitlines()[0]) for i, t in split_items(STORIES)] == [("S1", "## S1 - one"), ("S2", "## S2 - two")]
    assert split_items(STORIES)[0][1].endswith("- a")
    assert [i for i, _ in split_items("### Story s1: x\n### **S2** y")] == ["S1", "S2"]


@pytest.mark.parametrize(
    ("text", "message"),
    [("no stories", "no headings"), ("## S1\n## S1 again", "its own heading"),
     ("\n".join(f"## S{n}" for n in range(1, 12)), "too many")],
)
def test_an_unusable_stories_file_stops_the_run(session, text, message):
    with pytest.raises(StageFailed, match=message):
        session(*wrote("s.md", text)).go()


def test_stories_run_one_after_another_then_the_rest(session):
    client = session(*wrote("s.md", STORIES), *wrote("a.py"), review(9), *wrote("b.py"), review(9), *wrote("d.md"),
                     workflow=WORKFLOW + AFTER)
    client.go()
    titles = [line.strip() for line in client.lines if line.startswith("\n===")]
    assert [t.split(" (agent")[0] for t in titles] == [
        "=== plan", "=== make S1 (1 of 2)", "=== check S1 (1 of 2)", "=== make S2 (2 of 2)", "=== check S2 (2 of 2)", "=== docs",
    ]


def test_failures_are_counted_per_story(session):
    client = session(*wrote("s.md", STORIES), *wrote("a.py"), review(1), *wrote("a.py"), review(9),
                     *wrote("b.py"), review(1), *wrote("b.py"), review(1))
    with pytest.raises(StageFailed, match=r"check S2 \(2 of 2\): still failing after 2 tries"):
        client.go()


def test_resume_continues_at_the_story_that_stopped(session):
    with pytest.raises(StageFailed):
        session(*wrote("s.md", STORIES), *wrote("a.py"), review(9), *wrote("b.py"), review(2, "high"), said("hm")).go()
    client = session(*wrote("b.py"), review(9), resume=True)
    client.go()
    assert "continuing at story S2 (2 of 2)" in client.lines
    first = prompt(client.requests[0])
    assert "SECOND" in first and "FIRST" not in first and "[high]" in first
    assert len(client.requests) == 3


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("split: true, ", ""), "for_each must name an earlier stage with split"),
        (("must_write: s.md, ", ""), "must_write"),
        (("plan {goal}", "plan {item}"), "unknown placeholders"),
        (("on_fail: make", "on_fail: plan"), "cannot jump"),
        (("check, for_each: plan", "check"), "cannot jump|unknown placeholders"),
        (("describe {plan}", "describe {make}"), "unknown placeholders"),
        (("docs, type", "docs, for_each: plan, type"), None),
    ],
)
def test_loop_mistakes_are_rejected_before_running(session, change, message):
    text = (WORKFLOW + AFTER).replace(*change)
    if message is None:
        session(workflow=text)
    else:
        with pytest.raises(WorkflowError, match=message):
            session(workflow=text)


def test_a_loop_must_be_in_one_piece(session):
    split_up = WORKFLOW + AFTER + '  - {id: more, for_each: plan, type: write, agent: coder, prompt: "{item}"}\n'
    with pytest.raises(WorkflowError, match="next to each other"):
        session(workflow=split_up)
