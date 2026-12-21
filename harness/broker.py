"""The single checkpoint between a model request and a real action."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import jsonschema

from .agents import Profile
from .capabilities import Capability, Registry, ToolContext

# Effect class -> default decision (same idea as Orca's SafeDefaultPolicy)
SAFE_DEFAULT = {
    "pure": "allow",
    "read": "allow",
    "write": "approval",
    "external": "approval",
    "destructive": "deny",
}

DECLINED = "The user declined this action. Do not retry it unless the user asks you to."

_SECRET_MARKERS = ("token", "secret", "password", "authorization", "cookie", "credential", "api_key")

Approver = Callable[[Capability, dict], bool]


def redact(value):
    if isinstance(value, dict):
        return {
            k: "<redacted>" if any(m in str(k).lower() for m in _SECRET_MARKERS) else redact(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


def deny_all(cap: Capability, args: dict) -> bool:
    return False


class Broker:
    def __init__(
        self,
        registry: Registry,
        root: Path,
        audit_path: Path,
        approver: Approver = deny_all,
        protected: tuple[Path, ...] = (),
    ) -> None:
        self.registry = registry
        self.ctx = ToolContext(root=root.resolve(), protected=tuple(p.resolve() for p in protected))
        self.audit_path = audit_path
        self.approver = approver

    def _audit(self, **event) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(redact({"ts": time.time(), **event}), default=str) + "\n")

    def invoke(self, profile: Profile, tool_name: str, args: dict) -> tuple[str, bool]:
        """Return (result_text, is_error). Never raises for tool problems."""
        cap = self.registry.by_tool_name(tool_name)

        def finish(decision: str, text: str, is_error: bool) -> tuple[str, bool]:
            self._audit(
                agent=profile.id,
                capability=cap.id if cap else tool_name,
                decision=decision,
                args=args,
                is_error=is_error,
            )
            return text, is_error

        # 1. grant check
        if cap is None or cap.id not in profile.capabilities:
            return finish("deny", f"Capability {tool_name} is not granted to this agent.", True)
        # 2. input validation
        try:
            jsonschema.validate(args, cap.input_schema)
        except jsonschema.ValidationError as exc:
            return finish("invalid", f"Invalid input: {exc.message}", True)
        # 3. policy + 4. approval
        decision = SAFE_DEFAULT[cap.effect]
        if decision == "deny":
            return finish("deny", f"Policy denies {cap.effect} capabilities.", True)
        if decision == "approval" and not self.approver(cap, args):
            return finish("denied-by-user", DECLINED, True)
        # 5. run (short, sanitized error text - no stack traces to the model)
        try:
            return finish("allow", cap.run(args, self.ctx), False)
        except Exception as exc:  # noqa: BLE001 - every tool failure becomes a tool_result error
            return finish("error", f"{type(exc).__name__}: {exc}", True)
