from __future__ import annotations

import json

import httpx
import pytest

import harness.__main__ as cli
from harness.agents import resolve_agent
from harness.loop import run_turn
from harness.providers import MissingCredentials, OpenRouterAdapter, OpenRouterError, make_client
from tests.conftest import write


def ok(finish_reason="stop", **message):
    return httpx.Response(200, json={"choices": [{"finish_reason": finish_reason, "message": message}]})


def busy(raw="shared pool is busy"):
    return httpx.Response(429, json={"error": {"code": 429, "message": "Provider returned error", "metadata": {"raw": raw}}})


@pytest.fixture
def run(home, registry, make_broker):
    """Run one turn against scripted HTTP replies; returns (answer, request bodies, waits)."""
    write(home / "agents/reader/agent.yaml", "id: reader\nprovider: openrouter\ncapabilities:\n  allow: [fs.read]\n")
    profile = resolve_agent(home, registry, "reader")
    sent, waits = [], []

    def _run(*script):
        replies = list(script)

        def handle(request):
            sent.append(json.loads(request.content))
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        client = OpenRouterAdapter(httpx.Client(transport=httpx.MockTransport(handle)), sleep=waits.append)
        return run_turn(client, make_broker(), profile, [{"role": "user", "content": "go"}])

    _run.sent, _run.waits = sent, waits
    return _run


def test_tool_round_trip_keeps_reasoning(run):
    call = {"id": "a", "type": "function", "function": {"name": "fs_read", "arguments": '{"path": "README.md"}'}}
    answer = run(ok("tool_calls", content=None, reasoning="look first", tool_calls=[call]), ok(content="done"))
    assert answer == "done"
    assert run.sent[0]["model"] == "prime-intellect/intellect-4:free"
    assistant, result = run.sent[1]["messages"][-2:]
    assert assistant["reasoning"] == "look first" and assistant["tool_calls"][0]["id"] == "a"
    assert result == {"role": "tool", "tool_call_id": "a", "content": "hello world"}


def test_waits_and_retries_when_busy(run, capsys):
    in_200 = httpx.Response(200, json={"error": {"code": 503, "message": "overloaded"}})
    assert run(busy(), in_200, httpx.Response(502, text="<html>"), ok(content="hi")) == "hi"
    assert run.waits == [2, 4, 8]
    assert capsys.readouterr().err.count("retrying") == 3


def test_gives_up_after_about_a_minute(run):
    with pytest.raises(OpenRouterError, match="shared pool") as caught:
        run(*[busy()] * 7)
    assert caught.value.status_code == 429 and sum(run.waits) == 59


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        (busy("Rate limit exceeded: free-models-per-day"), 429),
        (httpx.Response(401, json={"error": {"code": 401, "message": "bad key"}}), 401),
        (httpx.Response(402, json={"error": {"code": 402, "message": "no credits"}}), 402),
        (httpx.ConnectError("no network"), None),
    ],
)
def test_errors_that_waiting_cannot_fix_are_not_retried(run, reply, status):
    with pytest.raises(OpenRouterError) as caught:
        run(reply)
    assert caught.value.status_code == status and run.waits == []


def test_cli_messages():
    assert cli._api_failure(OpenRouterError(401, "x")) == (cli.NO_CREDENTIALS["openrouter"], True)
    assert cli._api_failure(OpenRouterError(429, "busy")) == ("error: API returned 429: busy", False)
    assert "network" in cli._api_failure(OpenRouterError(None, "x"))[0]


def test_missing_keys_name_the_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-used")
    for provider, name in (("openrouter", "OPENROUTER_API_KEY"), ("groq", "GROQ_API_KEY")):
        monkeypatch.delenv(name, raising=False)
        with pytest.raises(MissingCredentials) as caught:
            make_client(provider)
        assert caught.value.provider == provider and name in cli.NO_CREDENTIALS[provider]
