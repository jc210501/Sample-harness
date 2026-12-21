from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import groq
import httpx
import pytest
from anthropic.types.beta import BetaMessage

import harness.__main__ as cli
from harness.providers import to_groq_messages
from harness.sessions import _plain, _restore
from tests.conftest import FakeClient, response, text, tool_use, write


class Client(FakeClient):
    def _create(self, **kwargs):
        reply = super()._create(**kwargs)
        if isinstance(reply, BaseException):
            raise reply
        return reply


@pytest.fixture
def chat(home, workspace, monkeypatch, capsys):
    """One start of the program. Returns (exit code, output, the client)."""
    monkeypatch.setattr(cli, "CONFIG_HOME", home)
    monkeypatch.setattr(cli, "ENV_FILE", home / "no.env")

    def _chat(typed, replies=(), args=("reader",), folder=workspace):
        client = Client(list(replies))
        lines = iter([*typed, "exit"])
        monkeypatch.setattr(cli, "make_client", lambda provider: client)
        monkeypatch.setattr(sys, "argv", ["harness", *args, "--workspace", str(folder)])
        monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
        code = cli.main()
        out = capsys.readouterr()
        return code, out.out + out.err, client

    return _chat


RESUME = ("reader", "--resume")


def test_resume_continues_the_conversation(chat):
    chat(["what is in README?"], [
        response("tool_use", SimpleNamespace(type="reasoning", text="look"), tool_use("r", "fs_read", {"path": "README.md"})),
        response("end_turn", text("hello world")),
    ])
    code, out, client = chat(["and again?"], [response("end_turn", text("still hello"))], RESUME)
    assert code == 0 and "resumed a chat of 1 turn(s)" in out and "you> what is in README?" in out
    sent = client.requests[0]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user", "assistant", "user"]
    groq_format = to_groq_messages("sys", sent)  # rebuilt blocks work with the real adapter
    assert groq_format[2]["reasoning"] == "look" and groq_format[2]["tool_calls"][0]["id"] == "r"
    assert groq_format[3] == {"role": "tool", "tool_call_id": "r", "content": "hello world"}

    _, out, client = chat(["third"], [response("end_turn", text("ok"))], RESUME)  # resumed turns are saved too
    assert "2 turn(s)" in out and len(client.requests[0]["messages"]) == 7


def test_without_resume_a_new_chat_starts_and_is_the_next_one_resumed(chat, sessions_dir):
    chat(["first"], [response("end_turn", text("a"))])
    _, _, client = chat(["second"], [response("end_turn", text("b"))])
    assert len(client.requests[0]["messages"]) == 1 and len(list(sessions_dir.iterdir())) == 2
    assert "you> second" in chat([], args=RESUME)[1]


def test_chats_are_kept_apart_by_agent_and_workspace(chat, tmp_path):
    chat(["hi"], [response("end_turn", text("a"))])
    (tmp_path / "other").mkdir()
    for args, folder in ((("coder", "--resume"), None), (RESUME, tmp_path / "other")):
        code, out, _ = chat([], args=args, **({"folder": folder} if folder else {}))
        assert code == 2 and "no saved chat" in out


def test_a_failed_turn_is_not_saved_and_an_empty_chat_leaves_no_file(chat, sessions_dir):
    chat([])
    assert not sessions_dir.exists()
    down = groq.APIConnectionError(request=httpx.Request("POST", "https://example.test"))
    chat(["one", "two"], [response("end_turn", text("a")), down])
    _, out, _ = chat([], args=RESUME)
    assert "1 turn(s)" in out and "you> one" in out


def test_permissions_come_from_the_config_not_the_saved_chat(chat, home):
    write_call = response("tool_use", tool_use("w", "fs_write", {"path": "x", "content": "x"}))
    chat(["hi"], [response("end_turn", text("a"))], ("coder",))
    write(home / "agents/coder/agent.yaml", "id: coder\ncapabilities:\n  allow: [fs.read]\n")
    _, _, client = chat(["write"], [write_call, response("end_turn", text("no"))], ("coder", "--resume"))
    assert [t["name"] for t in client.requests[0]["tools"]] == ["fs_read"]
    assert "not granted" in client.requests[1]["messages"][-1]["content"][0]["content"]


def test_half_written_last_turn_is_ignored(chat, sessions_dir):
    chat(["one"], [response("end_turn", text("a"))])
    (path,) = sessions_dir.iterdir()
    path.write_bytes(path.read_bytes() + b'{"type": "tur')
    chat(["two"], [response("end_turn", text("b"))], RESUME)
    assert "2 turn(s)" in chat([], args=RESUME)[1]


def test_anthropic_blocks_survive_unchanged():
    content = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": "t", "name": "fs_read", "input": {"path": "a"}},
    ]
    message = BetaMessage.model_validate({
        "id": "m", "type": "message", "role": "assistant", "model": "x", "content": content,
        "stop_reason": "tool_use", "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
    })
    saved = json.loads(json.dumps(_plain({"role": "assistant", "content": message.content})))
    assert _restore(saved, "anthropic")["content"] == content
    assert to_groq_messages("s", [_restore(saved, "groq")])[1]["tool_calls"][0]["id"] == "t"  # switching provider


def test_switching_to_anthropic_drops_what_it_cannot_read():
    blocks = [{"type": "reasoning", "text": "hm"}, {"type": "tool_use", "id": "t", "name": "n", "input": "{bad"}]
    assert _restore({"role": "assistant", "content": blocks}, "anthropic")["content"] == [
        {"type": "tool_use", "id": "t", "name": "n", "input": {}}
    ]
    assert _restore({"role": "assistant", "content": blocks[:1]}, "anthropic")["content"][0]["type"] == "text"
