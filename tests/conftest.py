from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from harness.broker import Broker
from harness.capabilities import Registry
from harness.tools import register_builtin_tools


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture(autouse=True)
def sessions_dir(tmp_path: Path, monkeypatch) -> Path:
    """Keep chats made by tests out of the real .mini/sessions."""
    monkeypatch.setattr("harness.__main__.SESSIONS_DIR", tmp_path / "sessions")
    return tmp_path / "sessions"


@pytest.fixture
def registry() -> Registry:
    reg = Registry()
    register_builtin_tools(reg)
    reg.freeze()
    return reg


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """A .mini config folder with a writer agent, a reader agent and one skill."""
    h = tmp_path / ".mini"
    write(h / "agents/coder/agent.yaml", "id: coder\ncapabilities:\n  allow: ['fs.*']\nskills: [style]\n")
    write(h / "agents/coder/system.md", "You are coder.")
    write(h / "agents/reader/agent.yaml", "id: reader\ncapabilities:\n  allow: [fs.read, fs.list]\n")
    write(h / "agents/reader/system.md", "You are reader.")
    write(h / "skills/style/SKILL.md", "---\nrequires: [fs.read]\n---\nUse type hints.")
    return h


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    write(ws / "README.md", "hello world")
    return ws


@pytest.fixture
def make_broker(registry: Registry, workspace: Path, home: Path):
    def _make(approve: bool = False) -> Broker:
        return Broker(registry, workspace, home / "audit.jsonl", approver=lambda agent, cap, args: approve)

    return _make


class FakeClient:
    """Stands in for anthropic.Anthropic(): returns scripted responses, records requests."""

    def __init__(self, responses: list) -> None:
        self._responses = list(responses)
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self._responses.pop(0)


def tool_use(id_: str, name: str, input_: dict):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=input_)


def text(t: str):
    return SimpleNamespace(type="text", text=t)


def response(stop_reason: str, *blocks):
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks))
