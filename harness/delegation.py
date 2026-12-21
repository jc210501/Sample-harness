"""Sub-agents: one agent hands a task to another, which never gets more power than the agent that asked."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable

from .agents import DELEGATE, AgentError, Profile, resolve_agent
from .broker import DECLINED, Broker
from .capabilities import Capability, ModelCallFailed, Registry, ToolContext, UserDeclined
from .loop import run_turn

_SCHEMA = {
    "type": "object",
    "properties": {
        "agent": {"type": "string", "description": "Id of the helper"},
        "task": {"type": "string", "minLength": 1, "description": "Everything the helper needs to know"},
    },
    "required": ["agent", "task"],
    "additionalProperties": False,
}


def narrow(parent: Profile, child: Profile) -> Profile:
    """The helper as it runs for this parent: only tools BOTH have, and no helpers of its own."""
    return replace(
        child,
        capabilities=(child.capabilities & parent.capabilities) - {DELEGATE},
        delegates=(),
        max_turns=min(child.max_turns, parent.max_turns),
        on_behalf_of=(*parent.on_behalf_of, parent.id),  # the parent's policy rules come along
    )


class Delegator:
    def __init__(self, say: Callable[[str], None] = print) -> None:
        self._say = say
        self._helpers: dict[str, Profile] = {}
        self._broker: Broker | None = None
        self._client_for: Callable[[str], object] | None = None
        self._use_fallbacks = True

    def capability(self) -> Capability:
        # "pure": handing over a task changes nothing by itself. Each thing the helper does is checked.
        return Capability(DELEGATE, "Give a task to a helper agent and get its answer.", _SCHEMA, "pure", self._run)

    def load(self, home: Path, registry: Registry, parents: Iterable[Profile]) -> list[Profile]:
        """Resolve every helper up front, so a mistake is found before anything runs."""
        for parent in parents:
            for agent_id in parent.delegates:
                if agent_id == parent.id:
                    raise AgentError(f"{parent.id}: an agent cannot delegate to itself")
                self._helpers[agent_id] = resolve_agent(home, registry, agent_id)
        return list(self._helpers.values())

    def ready(self, broker: Broker, client_for: Callable[[str], object], use_fallbacks: bool = True) -> None:
        self._broker, self._client_for, self._use_fallbacks = broker, client_for, use_fallbacks

    def _run(self, args: dict, ctx: ToolContext) -> str:
        parent: Profile = ctx.agent
        if args["agent"] not in parent.delegates:
            raise ValueError(f"{args['agent']!r} is not one of your helpers: {', '.join(parent.delegates)}")
        child = narrow(parent, self._helpers[args["agent"]])
        messages = [{"role": "user", "content": args["task"]}]  # the helper starts fresh: only the task
        self._say(f"\n[{parent.id} -> {child.id}] {_one_line(args['task'])}")
        try:
            answer = run_turn(self._client_for(child.provider), self._broker, child, messages, self._use_fallbacks)
        except Exception as exc:
            raise ModelCallFailed from exc
        self._say(f"[{child.id} -> {parent.id}] {_one_line(answer)}")

        last = messages[-1]
        if last["role"] == "user" and any(r["content"] == DECLINED for r in last["content"]):
            raise UserDeclined  # "no" to a helper is "no" to the agent that sent it
        if answer.rsplit("\n", 1)[-1].startswith("[stopped:"):
            raise RuntimeError(f"{child.id} did not finish: {answer}")
        return answer


def _one_line(text: str, limit: int = 200) -> str:
    line = "".join(c if c.isprintable() else " " for c in text)
    return line if len(line) <= limit else line[:limit] + "..."
