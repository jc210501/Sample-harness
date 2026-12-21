"""Load agent.yaml + system.md, attach skills, and resolve the exact grants."""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from pathlib import Path

import yaml

from .capabilities import Registry
from .providers import DEFAULT_MODELS, DEFAULT_PROVIDER


class AgentError(RuntimeError):
    pass


@dataclass(frozen=True)
class Profile:
    """The resolved 'badge' an agent runs with."""

    id: str
    provider: str
    model: str
    system: str
    capabilities: frozenset[str]
    skills: tuple[str, ...]
    max_turns: int


def _expand(patterns: list[str], registry: Registry) -> set[str]:
    result: set[str] = set()
    for pattern in patterns:
        matches = [cid for cid in registry.ids() if fnmatch.fnmatchcase(cid, pattern)]
        if not matches and not any(ch in pattern for ch in "*?["):
            raise AgentError(f"capability not registered: {pattern}")  # catches typos
        result.update(matches)
    return result


def _read_frontmatter(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    if text.startswith("---"):
        _, meta, body = text.split("---", 2)
        return yaml.safe_load(meta) or {}, body.strip()
    return {}, text.strip()


def resolve_agent(home: Path, registry: Registry, agent_id: str) -> Profile:
    folder = home / "agents" / agent_id
    manifest = folder / "agent.yaml"
    if not manifest.is_file():
        raise AgentError(f"agent not found: {agent_id} (expected {manifest})")
    spec = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    if spec.get("id") != agent_id:
        raise AgentError(f"{manifest}: id must be {agent_id!r}")

    provider = str(spec.get("provider") or DEFAULT_PROVIDER)
    if provider not in DEFAULT_MODELS:
        raise AgentError(f"unknown provider {provider!r} (expected one of {sorted(DEFAULT_MODELS)})")

    caps_cfg = spec.get("capabilities") or {}
    granted = frozenset(_expand(caps_cfg.get("allow", []), registry) - _expand(caps_cfg.get("deny", []), registry))

    system = (folder / "system.md").read_text(encoding="utf-8").strip()
    skills = tuple(spec.get("skills") or ())
    for skill_id in skills:
        skill_file = home / "skills" / skill_id / "SKILL.md"
        if not skill_file.is_file():
            raise AgentError(f"skill not found: {skill_id}")
        meta, body = _read_frontmatter(skill_file)
        missing = set(meta.get("requires") or ()) - granted
        if missing:  # a skill can never ADD power to an agent
            raise AgentError(f"skill {skill_id!r} requires ungranted capabilities: {sorted(missing)}")
        system += f'\n\n<skill id="{skill_id}">\n{body}\n</skill>'

    max_turns = int((spec.get("limits") or {}).get("max_turns", 20))
    if not 1 <= max_turns <= 100:
        raise AgentError("limits.max_turns must be between 1 and 100")

    return Profile(
        id=agent_id,
        provider=provider,
        model=str(spec.get("model") or DEFAULT_MODELS[provider]),
        system=system,
        capabilities=granted,
        skills=skills,
        max_turns=max_turns,
    )
