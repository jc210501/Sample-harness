"""Capabilities (tools) and the registry that holds them."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

EFFECTS = ("pure", "read", "write", "external", "destructive")


@dataclass(frozen=True)
class ToolContext:
    """What a tool is allowed to know about its environment."""

    root: Path  # the workspace; file tools must stay inside it
    protected: tuple[Path, ...] = ()  # folders no file tool may touch, even inside the workspace
    agent: object = None  # the Profile of the agent making this call
    written: list[str] = field(default_factory=list)  # files really written so far, by any agent


class UserDeclined(Exception):
    """Raised by a tool when the user said no to something inside it."""


class ModelCallFailed(Exception):
    """Raised by a tool when a sub-agent's model could not be called. Its cause is the real error."""


@dataclass(frozen=True)
class Capability:
    id: str  # stable ID, e.g. "fs.read" - used by grants, policy and audit
    description: str  # shown to the model
    input_schema: dict  # JSON Schema the input must match
    effect: str  # one of EFFECTS
    run: Callable[[dict, ToolContext], str]

    def __post_init__(self) -> None:
        if self.effect not in EFFECTS:
            raise ValueError(f"{self.id}: unknown effect {self.effect!r}")

    @property
    def tool_name(self) -> str:
        """Name shown to the model. API tool names allow only [a-zA-Z0-9_-]."""
        return re.sub(r"[^a-zA-Z0-9_-]", "_", self.id)

    def to_api_tool(self) -> dict:
        return {
            "name": self.tool_name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class Registry:
    """One directory of every capability. Frozen after startup."""

    def __init__(self) -> None:
        self._caps: dict[str, Capability] = {}
        self._frozen = False

    def register(self, cap: Capability) -> None:
        if self._frozen:
            raise RuntimeError("registry is frozen")
        if cap.id in self._caps:
            raise ValueError(f"duplicate capability {cap.id}")
        if any(c.tool_name == cap.tool_name for c in self._caps.values()):
            raise ValueError(f"tool name clash for {cap.id}")
        self._caps[cap.id] = cap

    def freeze(self) -> None:
        self._frozen = True

    def ids(self) -> list[str]:
        return sorted(self._caps)

    def get(self, cap_id: str) -> Capability | None:
        return self._caps.get(cap_id)

    def by_tool_name(self, name: str) -> Capability | None:
        return next((c for c in self._caps.values() if c.tool_name == name), None)
