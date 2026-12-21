"""Saved chats: what was said, one completed turn at a time. Permissions are never saved, only the conversation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from .agents import Profile
from .runs import RunLog


class SessionError(RuntimeError):
    pass


class ChatSession:
    """A conversation plus the file it is saved in. The file is created with the first completed turn."""

    def __init__(self, folder: Path, profile: Profile, workspace: Path) -> None:
        self._folder = folder
        self._profile = profile
        self._workspace = str(workspace)
        self._log: RunLog | None = None
        self.messages: list = []
        self.turns: list[tuple[str, str]] = []  # (what you typed, the answer), to show when resuming

    def load_latest(self) -> None:
        log = RunLog.latest(self._folder, agent=self._profile.id, workspace=self._workspace)
        if log is None:
            raise SessionError(f"no saved chat with {self._profile.id!r} in this workspace")
        for event in log.events()[1:]:
            self.messages.extend(_restore(m, self._profile.provider) for m in event["messages"])
            self.turns.append((event["messages"][0]["content"], event["answer"]))
        log.drop_partial_line()
        self._log = log

    def save_turn(self, start: int, answer: str) -> None:
        """Save the messages added since `start`. Call it only for a turn that completed."""
        if self._log is None:
            self._log = RunLog.create(self._folder)
            self._log.append({"type": "started", "agent": self._profile.id, "workspace": self._workspace})
        self._log.append({"type": "turn", "messages": _plain(self.messages[start:]), "answer": answer})
        self.turns.append((self.messages[start]["content"], answer))


def _plain(value):
    """Turn a provider's message objects into plain JSON values."""
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, SimpleNamespace):
        return _plain(vars(value))
    if hasattr(value, "model_dump"):  # the Anthropic SDK's own classes
        return value.model_dump(mode="json", exclude_unset=True)
    return value


def _restore(message: dict, provider: str) -> dict:
    """Rebuild a saved message for the agent's current provider, which may not be the one that wrote it."""
    if message["role"] != "assistant":
        return message
    blocks = message["content"]
    if provider != "anthropic":
        return {**message, "content": [SimpleNamespace(**b) for b in blocks]}  # what the other adapters read
    kept = []
    for block in blocks:
        if block["type"] == "reasoning":  # another provider's; Anthropic does not know it
            continue
        if block["type"] == "tool_use" and not isinstance(block["input"], dict):  # unparseable, already refused
            block = {**block, "input": {}}
        kept.append(block)
    return {**message, "content": kept or [{"type": "text", "text": "(no answer)"}]}
