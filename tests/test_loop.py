from __future__ import annotations

from harness.agents import resolve_agent
from harness.loop import FALLBACK_BETA, run_turn
from tests.conftest import FakeClient, response, text, tool_use


def test_tool_call_then_final_answer(home, registry, make_broker):
    client = FakeClient([
        response("tool_use", text("Let me look."), tool_use("t1", "fs_read", {"path": "README.md"})),
        response("end_turn", text("The README says hello world.")),
    ])
    messages = [{"role": "user", "content": "What does the README say?"}]

    answer = run_turn(client, make_broker(), resolve_agent(home, registry, "reader"), messages)

    assert answer == "The README says hello world."
    # user -> assistant(tool_use) -> user(tool_result) -> assistant(final)
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    result = messages[2]["content"][0]
    assert result == {"type": "tool_result", "tool_use_id": "t1", "content": "hello world", "is_error": False}


def test_model_only_sees_granted_tools(home, registry, make_broker):
    client = FakeClient([response("end_turn", text("ok"))])
    run_turn(client, make_broker(), resolve_agent(home, registry, "reader"), [{"role": "user", "content": "hi"}])
    assert [t["name"] for t in client.requests[0]["tools"]] == ["fs_list", "fs_read"]


def test_parallel_tool_results_go_back_in_one_message(home, registry, make_broker):
    client = FakeClient([
        response("tool_use", tool_use("a", "fs_list", {"path": "."}), tool_use("b", "fs_read", {"path": "README.md"})),
        response("end_turn", text("done")),
    ])
    messages = [{"role": "user", "content": "look around"}]
    run_turn(client, make_broker(), resolve_agent(home, registry, "reader"), messages)
    assert [r["tool_use_id"] for r in messages[2]["content"]] == ["a", "b"]


def test_denied_tool_is_reported_to_model_as_error(home, registry, make_broker, workspace):
    client = FakeClient([
        response("tool_use", tool_use("w", "fs_write", {"path": "x.txt", "content": "hi"})),
        response("end_turn", text("I could not write.")),
    ])
    messages = [{"role": "user", "content": "write x.txt"}]
    run_turn(client, make_broker(approve=False), resolve_agent(home, registry, "coder"), messages)
    assert messages[2]["content"][0]["is_error"] is True
    assert not (workspace / "x.txt").exists()


def test_declining_ends_the_turn_and_skips_remaining_calls(home, registry, make_broker, workspace):
    client = FakeClient([
        response(
            "tool_use",
            tool_use("r", "fs_read", {"path": "README.md"}),
            tool_use("w1", "fs_write", {"path": "x.txt", "content": "hi"}),
            tool_use("w2", "fs_write", {"path": "y.txt", "content": "hi"}),
        ),
        response("end_turn", text("ok, leaving it")),
    ])
    broker = make_broker()
    asked = []
    broker.approver = lambda agent, cap, args: asked.append(args["path"])  # returns None: declined
    profile = resolve_agent(home, registry, "coder")
    messages = [{"role": "user", "content": "write files"}]

    assert "you declined fs_write" in run_turn(client, broker, profile, messages)
    assert asked == ["x.txt"] and len(client.requests) == 1
    assert [(r["tool_use_id"], r["is_error"]) for r in messages[-1]["content"]] == [("r", False), ("w1", True), ("w2", True)]
    assert not (workspace / "x.txt").exists() and not (workspace / "y.txt").exists()

    messages.append({"role": "user", "content": "never mind"})
    assert run_turn(client, broker, profile, messages) == "ok, leaving it"


def test_max_turns_stops_a_looping_model(home, registry, make_broker):
    (home / "agents/reader/agent.yaml").write_text(
        "id: reader\ncapabilities:\n  allow: [fs.list]\nlimits:\n  max_turns: 3\n", encoding="utf-8"
    )
    client = FakeClient([response("tool_use", tool_use(f"t{i}", "fs_list", {"path": "."})) for i in range(5)])
    answer = run_turn(client, make_broker(), resolve_agent(home, registry, "reader"), [{"role": "user", "content": "go"}])
    assert answer == "[stopped: reached max_turns=3]"
    assert len(client.requests) == 3


def test_refusal_is_surfaced(home, registry, make_broker):
    client = FakeClient([response("refusal")])
    answer = run_turn(client, make_broker(), resolve_agent(home, registry, "reader"), [{"role": "user", "content": "x"}])
    assert "[stopped: refusal]" in answer


def test_fallbacks_are_on_by_default_and_can_be_disabled(home, registry, make_broker):
    profile = resolve_agent(home, registry, "reader")
    on = FakeClient([response("end_turn", text("ok"))])
    run_turn(on, make_broker(), profile, [{"role": "user", "content": "hi"}])
    assert on.requests[0]["betas"] == [FALLBACK_BETA] and on.requests[0]["fallbacks"] == "default"

    off = FakeClient([response("end_turn", text("ok"))])
    run_turn(off, make_broker(), profile, [{"role": "user", "content": "hi"}], use_fallbacks=False)
    assert "betas" not in off.requests[0] and "fallbacks" not in off.requests[0]
