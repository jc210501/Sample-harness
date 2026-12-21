"""Policy: what an agent's tool call needs before it may run. Rules can only make the defaults stricter."""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass
from pathlib import Path

import jsonschema
import yaml

from .capabilities import Capability, Registry, ToolContext
from .tools import path_is_inside, safe_path

# Effect class -> default decision (same idea as Orca's SafeDefaultPolicy)
SAFE_DEFAULT = {
    "pure": "allow",
    "read": "allow",
    "write": "approval",
    "external": "approval",
    "destructive": "deny",
}
_STRICTNESS = ("allow", "approval", "deny")
_DECISIONS = {"ask": "approval", "deny": "deny"}  # no "allow": a rule must never remove a check
ENGINE_ID = "workflow"  # the id test stages run under

_NAMES = {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}}
_SCHEMA = {
    "type": "object",
    "properties": {
        "rules": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "agents": _NAMES,
                    "tools": _NAMES,
                    "decision": {"enum": sorted(_DECISIONS)},
                    "reason": {"type": "string", "minLength": 1},
                    "inside": _NAMES,
                    "outside": _NAMES,
                },
                "required": ["agents", "tools", "decision", "reason"],
                "not": {"required": ["inside", "outside"]},
                "additionalProperties": False,
            },
        }
    },
    "required": ["rules"],
    "additionalProperties": False,
}


class PolicyError(RuntimeError):
    """The policy file is wrong. The harness must not start, or a rule might silently not apply."""


@dataclass(frozen=True)
class Policy:
    rules: tuple[dict, ...] = ()

    def decide(self, agent_ids: tuple[str, ...], cap: Capability, args: dict, ctx: ToolContext) -> tuple[str, str]:
        """Return (allow | approval | deny, why). The strictest of the default and every matching rule wins.

        A sub-agent is checked under its own id and the id of the agent that asked, so handing work
        to a helper never gets around a rule.
        """
        decision, reason = SAFE_DEFAULT[cap.effect], f"{cap.effect} tools: {SAFE_DEFAULT[cap.effect]} by default"
        for rule in self.rules:
            wanted = _DECISIONS[rule["decision"]]
            if _STRICTNESS.index(wanted) > _STRICTNESS.index(decision) and _matches(rule, agent_ids, cap, args, ctx):
                decision, reason = wanted, rule["reason"]
        return decision, reason


def _matches(rule: dict, agent_ids: tuple[str, ...], cap: Capability, args: dict, ctx: ToolContext) -> bool:
    if not any(fnmatch.fnmatchcase(agent_id, a) for agent_id in agent_ids for a in rule["agents"]):
        return False
    if not any(fnmatch.fnmatchcase(cap.id, t) for t in rule["tools"]):
        return False
    folders = rule.get("inside") or rule.get("outside")
    if not folders:
        return True
    try:
        real = safe_path(ctx, args["path"])
    except (OSError, ValueError):  # the tool would refuse this path too
        return True
    # Look at the path as asked for AND where it really points, so a link can't be used to dodge a rule.
    asked = Path(os.path.normpath(ctx.root / args["path"]))
    within = [any(path_is_inside(p, ctx.root / folder) for folder in folders) for p in (asked, real)]
    return any(within) if "inside" in rule else not all(within)


def load_policy(home: Path, registry: Registry) -> Policy:
    """Read policy.yaml. No file means defaults only; a file with any mistake in it is an error."""
    path = home / "policy.yaml"
    if not path.exists():
        return Policy()
    try:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        jsonschema.validate(spec, _SCHEMA)
    except yaml.YAMLError as exc:
        raise PolicyError(f"{path}: {exc}") from None
    except jsonschema.ValidationError as exc:
        where = "/".join(str(p) for p in exc.absolute_path) or "file"
        raise PolicyError(f"{path}: {where}: {exc.message}") from None

    agents = [p.parent.name for p in (home / "agents").glob("*/agent.yaml")] + [ENGINE_ID]
    for number, rule in enumerate(spec["rules"], 1):
        for kind, patterns, known in (("agent", rule["agents"], agents), ("tool", rule["tools"], registry.ids())):
            for pattern in patterns:  # a typo would otherwise be a rule that never applies
                if not fnmatch.filter(known, pattern):
                    raise PolicyError(f"{path}: rule {number}: no {kind} matches {pattern!r}")
        folders = rule.get("inside") or rule.get("outside") or []
        for cap_id in registry.ids():
            if folders and any(fnmatch.fnmatchcase(cap_id, t) for t in rule["tools"]):
                if "path" not in registry.get(cap_id).input_schema.get("required", ()):
                    raise PolicyError(f"{path}: rule {number}: {cap_id} has no path, so inside/outside can't apply")
        for folder in folders:
            if Path(folder).is_absolute() or ".." in Path(folder).parts or any(c in folder for c in "*?["):
                raise PolicyError(f"{path}: rule {number}: {folder!r} must be a plain path inside the workspace")
    return Policy(tuple(spec["rules"]))
