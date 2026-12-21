from __future__ import annotations

from types import SimpleNamespace as NS

import groq
import httpx
import pytest

from harness.agents import AgentError, resolve_agent
from harness.loop import run_turn
from harness.providers import GroqAdapter
from tests.conftest import write


def completion(finish_reason, content=None, calls=(), reasoning=None):
    tool_calls = [NS(id=i, function=NS(name=n, arguments=a)) for i, n, a in calls] or None
    return NS(choices=[NS(finish_reason=finish_reason, message=NS(content=content, tool_calls=tool_calls, reasoning=reasoning))])


def bad_request(code):
    resp = httpx.Response(400, request=httpx.Request("POST", "https://example.test"))
    return groq.BadRequestError("bad", response=resp, body={"error": {"code": code}})


class FakeGroq:
    def __init__(self, *script):
        self.script, self.requests = list(script), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def run(home, registry, make_broker):
    def _run(fake, messages=None):
        messages = messages if messages is not None else [{"role": "user", "content": "go"}]
        return run_turn(GroqAdapter(fake), make_broker(), resolve_agent(home, registry, "reader"), messages)

    return _run


def test_tool_round_trip_uses_groq_format(run):
    fake = FakeGroq(
        completion("tool_calls", calls=[("a", "fs_read", '{"path": "README.md"}'), ("b", "fs_read", '{"path": "../x"}')]),
        completion("stop", "done"),
    )
    assert run(fake) == "done"
    first, second = fake.requests
    assert first["model"] == "openai/gpt-oss-120b"
    assert "betas" not in first and "fallbacks" not in first
    assert [t["function"]["name"] for t in first["tools"]] == ["fs_list", "fs_read"]
    system, user, assistant, ok, failed = second["messages"]
    assert system == {"role": "system", "content": "You are reader."}
    assert user == {"role": "user", "content": "go"}
    assert [c["id"] for c in assistant["tool_calls"]] == ["a", "b"]
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"path": "README.md"}'
    assert ok == {"role": "tool", "tool_call_id": "a", "content": "hello world"}
    assert failed["tool_call_id"] == "b" and failed["content"].startswith("ERROR: ")


def test_reasoning_is_sent_back_but_not_shown(run):
    fake = FakeGroq(
        completion("tool_calls", calls=[("a", "fs_list", '{"path": "."}')], reasoning="look first"),
        completion("stop", "done", reasoning="now answer"),
    )
    assert run(fake) == "done"
    assert fake.requests[1]["messages"][2]["reasoning"] == "look first"


def test_malformed_arguments_are_rejected_by_the_broker(run):
    fake = FakeGroq(completion("tool_calls", calls=[("a", "fs_read", '{"path":')]), completion("stop", "ok"))
    run(fake)
    assistant, result = fake.requests[1]["messages"][-2:]
    assert "Invalid input" in result["content"]
    assert assistant["tool_calls"][0]["function"]["arguments"] == "{}"


def test_cut_off_tool_call_is_not_run_or_kept(run):
    messages = [{"role": "user", "content": "go"}]
    fake = FakeGroq(completion("length", calls=[("a", "fs_read", '{"path": "README.md"}')]))
    assert "[stopped: max_tokens]" in run(fake, messages)
    assert messages[-1] == {"role": "assistant", "content": []}


def test_model_generated_bad_tool_call_is_retried(run):
    fake = FakeGroq(bad_request("tool_use_failed"), completion("stop", "ok"))
    assert run(fake) == "ok"


def test_other_bad_requests_are_not_retried(run):
    fake = FakeGroq(bad_request("context_length_exceeded"), completion("stop", "ok"))
    with pytest.raises(groq.BadRequestError):
        run(fake)
    assert len(fake.requests) == 1


def test_provider_selection(home, registry):
    default = resolve_agent(home, registry, "reader")
    assert (default.provider, default.model) == ("groq", "openai/gpt-oss-120b")
    write(home / "agents/reader/agent.yaml", "id: reader\nprovider: anthropic\n")
    claude = resolve_agent(home, registry, "reader")
    assert (claude.provider, claude.model) == ("anthropic", "claude-opus-5-5")
    write(home / "agents/reader/agent.yaml", "id: reader\nprovider: nope\n")
    with pytest.raises(AgentError, match="unknown provider"):
        resolve_agent(home, registry, "reader")
