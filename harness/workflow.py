"""Workflows: run agents stage by stage. Code, not the model, decides whether a stage passed."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import jsonschema
import yaml

from .agents import Profile, resolve_agent
from .broker import DECLINED, POLICY_DENIED, Broker
from .capabilities import Registry
from .loop import run_turn
from .policy import ENGINE_ID
from .runs import RunLog
from .tools import safe_path

NOTHING_YET = "(nothing yet)"
REVIEW_REPLIES = 3  # chances to answer in the required format
MAX_ITEMS = 10  # most stories one run will loop over

_TEXT = {"type": "string", "minLength": 1}
_WRITE_STAGE = {
    "type": "object",
    "properties": {
        "id": _TEXT,
        "for_each": _TEXT,
        "type": {"const": "write"},
        "agent": _TEXT,
        "prompt": _TEXT,
        "must_write": _TEXT,
        "approval": {"type": "boolean"},
        "split": {"const": True},
    },
    "required": ["id", "type", "agent", "prompt"],
    "dependentRequired": {"split": ["must_write"]},
    "additionalProperties": False,
}
_REVIEW_STAGE = {
    "type": "object",
    "properties": {
        "id": _TEXT,
        "for_each": _TEXT,
        "type": {"const": "review"},
        "agent": _TEXT,
        "prompt": _TEXT,
        "min_score": {"type": "integer", "minimum": 1, "maximum": 10},
        "on_fail": _TEXT,
        "max_tries": {"type": "integer", "minimum": 1, "maximum": 10},
    },
    "required": ["id", "type", "agent", "prompt", "min_score", "on_fail", "max_tries"],
    "additionalProperties": False,
}
_TEST_STAGE = {  # no agent: the engine runs the tests itself, so no model can claim they passed
    "type": "object",
    "properties": {
        "id": _TEXT,
        "for_each": _TEXT,
        "type": {"const": "test"},
        "on_fail": _TEXT,
        "max_tries": {"type": "integer", "minimum": 1, "maximum": 10},
    },
    "required": ["id", "type", "on_fail", "max_tries"],
    "additionalProperties": False,
}
_STAGE_SCHEMAS = {"write": _WRITE_STAGE, "review": _REVIEW_STAGE, "test": _TEST_STAGE}
# Test stages go through the broker like any agent, so they are approved and audited the same way.
_ENGINE = Profile(ENGINE_ID, "", "", "", frozenset({"tests.run"}), (), 1)
_WORKFLOW_SCHEMA = {
    "type": "object",
    "properties": {"id": _TEXT, "stages": {"type": "array", "minItems": 1, "items": {"type": "object"}}},
    "required": ["id", "stages"],
    "additionalProperties": False,
}

_REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 0, "maximum": 10},
        "problems": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "severity": {"enum": ["low", "medium", "high"]},
                    "file": {"type": "string"},
                    "problem": _TEXT,
                },
                "required": ["severity", "file", "problem"],
            },
        },
    },
    "required": ["score", "problems"],
}
_REVIEW_FORMAT = (
    "Finish with ONLY a JSON object in this form, where score is a whole number from 0 to 10, severity is "
    'low, medium or high, and problems is [] if there are none: {"score": 7, "problems": '
    '[{"severity": "high", "file": "app.py", "problem": "what is wrong"}]}'
)


class WorkflowError(RuntimeError):
    """The workflow file is wrong; nothing has run."""


class StageFailed(RuntimeError):
    """A stage did not pass its gate; the run stops here."""


@dataclass(frozen=True)
class Workflow:
    id: str
    stages: tuple[dict, ...]
    profiles: dict[str, Profile]  # stage id -> the agent that runs it (test stages have none)

    @property
    def digest(self) -> str:
        """Changes when any stage, prompt or gate changes. Agents are not included."""
        return hashlib.sha256(json.dumps(self.stages, sort_keys=True).encode()).hexdigest()


def _check(value: object, schema: dict, where: str) -> None:
    try:
        jsonschema.validate(value, schema)
    except jsonschema.ValidationError as exc:
        raise WorkflowError(f"{where}: {exc.message}") from None


def load_workflow(home: Path, registry: Registry, workflow_id: str) -> Workflow:
    """Read the file and check everything that can be checked before spending any model calls."""
    path = home / "workflows" / f"{workflow_id}.yaml"
    if not path.is_file():
        raise WorkflowError(f"workflow not found: {workflow_id} (expected {path})")
    try:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise WorkflowError(f"{path}: {exc}") from None
    _check(spec, _WORKFLOW_SCHEMA, str(path))
    if spec["id"] != workflow_id:
        raise WorkflowError(f"{path}: id must be {workflow_id!r}")

    stages = spec["stages"]
    for number, stage in enumerate(stages, 1):
        kind = stage.get("type")
        if kind not in _STAGE_SCHEMAS:
            raise WorkflowError(f"{path}: stage {number}: type must be one of {sorted(_STAGE_SCHEMAS)}")
        _check(stage, _STAGE_SCHEMAS[kind], f"{path}: stage {number}")
    ids = [s["id"] for s in stages]
    if len(set(ids)) != len(ids) or {"goal", "item"} & set(ids):
        raise WorkflowError(f"{path}: stage ids must be unique, and 'goal' and 'item' are reserved")
    loops = [s.get("for_each") for s in stages]

    profiles = {}
    for index, stage in enumerate(stages):
        if "on_fail" in stage and stage["on_fail"] not in [s["id"] for s in stages[:index] if s["type"] == "write"]:
            raise WorkflowError(f"stage {stage['id']!r}: on_fail must name an earlier write stage")
        loop = loops[index]
        if loop and loop not in [s["id"] for s in stages[:index] if s.get("split")]:
            raise WorkflowError(f"stage {stage['id']!r}: for_each must name an earlier stage with split: true")
        if loop and loops[index - 1] != loop and loop in loops[:index]:
            raise WorkflowError(f"stage {stage['id']!r}: stages with the same for_each must be next to each other")
        if "on_fail" in stage and set(loops[ids.index(stage["on_fail"]) : index + 1]) != {loop}:
            raise WorkflowError(f"stage {stage['id']!r}: on_fail cannot jump into, out of or over a for_each loop")
        if stage["type"] == "test":
            continue
        profile = profiles[stage["id"]] = resolve_agent(home, registry, stage["agent"])
        unknown = set(re.findall(r"\{(\w+)\}", stage["prompt"])) - {"goal", *(["item"] if loop else [])}
        unknown -= {i for i, other in zip(ids, loops) if other in (None, loop)}  # a loop's own outputs stay inside it
        if unknown:
            raise WorkflowError(f"stage {stage['id']!r}: unknown placeholders {sorted(unknown)}")
        if stage["type"] == "review":
            risky = [c for c in sorted(profile.capabilities) if registry.get(c).effect not in ("pure", "read")]
            if risky:  # a critic that can edit could change the work it is judging
                raise WorkflowError(f"stage {stage['id']!r}: reviewer {profile.id!r} must be read-only, has {risky}")
    return Workflow(workflow_id, tuple(stages), profiles)


def _fill(template: str, values: dict[str, str]) -> str:
    # One pass, so text that came from a model or a file is never itself expanded.
    return re.sub(r"\{(\w+)\}", lambda m: values.get(m[1], NOTHING_YET), template)


def split_items(text: str) -> list[tuple[str, str]]:
    """Cut a stories document into (id, text) at its "## S1 ..." headings. Raise ValueError if that can't work."""
    starts = list(re.finditer(r"^#{1,6}[ \t]+\**(?:Story[ \t]+)?(S\d+)\b", text, re.MULTILINE | re.IGNORECASE))
    ids = [m[1].upper() for m in starts]
    if not ids:
        raise ValueError('no headings like "## S1 - title" found')
    if len(set(ids)) != len(ids):
        raise ValueError(f"each story needs its own heading and id, found {ids}")
    if len(ids) > MAX_ITEMS:
        raise ValueError(f"{len(ids)} stories are too many (at most {MAX_ITEMS})")
    ends = [m.start() for m in starts[1:]] + [len(text)]
    return [(id_, text[m.start() : end].strip()) for id_, m, end in zip(ids, starts, ends)]


def _parse_review(answer: str) -> dict:
    """Raise ValueError if the reply is not a valid review."""
    try:
        review = json.loads(answer[answer.find("{") : answer.rfind("}") + 1])
        jsonschema.validate(review, _REVIEW_SCHEMA)
    except json.JSONDecodeError:
        raise ValueError("the reply is not one JSON object") from None
    except jsonschema.ValidationError as exc:
        raise ValueError(exc.message) from None
    return review


def review_passes(review: dict, min_score: int) -> bool:
    """The review gate. The reviewer supplies the evidence; this rule makes the decision."""
    return review["score"] >= min_score and all(p["severity"] != "high" for p in review["problems"])


def _describe(review: dict) -> str:
    lines = [f"- [{p['severity']}] {p['file']}: {p['problem']}" for p in review["problems"]]
    return "\n".join([f"Score: {review['score']}/10", *(lines or ["No problems listed."])])


class WorkflowRun:
    def __init__(
        self,
        workflow: Workflow,
        broker: Broker,
        client_for: Callable[[str], object],  # provider name -> client
        approve: Callable[[str, str], bool],  # (file name, its text) -> did the human approve?
        say: Callable[[str], None] = print,
        use_fallbacks: bool = True,
        runs_dir: Path | None = None,  # where to save progress; None = don't
    ) -> None:
        self.workflow = workflow
        self.broker = broker
        self.client_for = client_for
        self.approve = approve
        self.say = say
        self.use_fallbacks = use_fallbacks
        self.runs_dir = runs_dir
        self.log: RunLog | None = None
        # Progress. Only _apply changes these, so a live run and a replayed one cannot differ.
        self.outputs: dict[str, str] = {}
        self.files: dict[str, list[str]] = {}
        self.failures: dict[str, int] = {}  # test or review stage -> times it failed
        self.index = 0
        self.item = 0  # which story, while inside a for_each loop

    def run(self, goal: str) -> None:
        """Run every stage in order. Raises StageFailed at the first gate that cannot be passed."""
        if self.runs_dir:
            self.log = RunLog.create(self.runs_dir)
        self._record(
            type="started",
            workflow=self.workflow.id,
            digest=self.workflow.digest,
            workspace=str(self.broker.ctx.root),
            goal=goal,
        )
        self._run_stages()

    def load_saved(self) -> None:
        """Rebuild the progress of the latest run here from its log. Raises WorkflowError if it can't continue."""
        log = RunLog.latest(self.runs_dir, workflow=self.workflow.id, workspace=str(self.broker.ctx.root))
        if log is None:
            raise WorkflowError(f"no saved run of {self.workflow.id!r} in this workspace")
        events = log.events()
        if events[-1]["type"] == "finished":
            raise WorkflowError("the latest run here already finished - start a new one")
        if events[0]["digest"] != self.workflow.digest:  # earlier stages passed different prompts or gates
            raise WorkflowError(f"{self.workflow.id}.yaml has changed since that run - start a new one")
        for event in events:
            self._apply(event)
        log.drop_partial_line()
        self.log = log

    def resume(self) -> None:
        """Continue after load_saved(): stages that passed are not run again."""
        stages = self.workflow.stages
        self.say(f"goal={self.outputs['goal']}")
        for stage in stages[: self.index]:
            self.say(f"already passed: {stage['id']}")
            if "must_write" in stage:
                target = safe_path(self.broker.ctx, stage["must_write"])
                if not target.is_file() or target.read_text(encoding="utf-8") != self.outputs[stage["id"]]:
                    self.say(f"  note: {stage['must_write']} was changed since; using the text that passed")
        if self.item:
            self.say(f"continuing at story{self._current_item()[2]}")
        self._run_stages()

    def _record(self, **event) -> None:
        if self.log:
            self.log.append(event)
        self._apply(event)

    def _apply(self, event: dict) -> None:
        ids = [s["id"] for s in self.workflow.stages]
        kind, stage_id = event["type"], event.get("stage")
        if kind == "started":
            self.outputs, self.files, self.failures, self.index = {"goal": event["goal"]}, {}, {}, 0
            self.item = 0
        elif kind == "files_written":  # recorded even if the stage then fails: the files are on disk
            files = self.files.setdefault(stage_id, [])
            files.extend(f for f in event["files"] if f not in files)  # a fix may touch only some of them
        elif kind == "stage_passed":
            self.outputs[stage_id] = event["output"]
            self._advance(ids.index(stage_id))
        elif kind in ("test_failed", "review_failed"):
            self.outputs[stage_id] = event["output"]
            self.failures[stage_id] = self.failures.get(stage_id, 0) + 1
            self.index = ids.index(self.workflow.stages[ids.index(stage_id)]["on_fail"])

    def _advance(self, index: int) -> None:
        """Move on from a passed stage: usually to the next one, or back to the top of the loop for the next story."""
        loops = [s.get("for_each") for s in self.workflow.stages]
        loop = loops[index]
        self.index = index + 1
        if loop and loop not in loops[index + 1 :]:  # that was the loop's last stage
            self.item += 1
            if self.item < len(split_items(self.outputs[loop])):
                self.index = loops.index(loop)
                for stage in self.workflow.stages[self.index : index + 1]:  # each story starts clean
                    for progress in (self.outputs, self.files, self.failures):
                        progress.pop(stage["id"], None)
            else:
                self.item = 0

    def _current_item(self) -> tuple[str, str, str]:
        """(id, text, label) of the story being worked on; empty outside a loop."""
        if self.index >= len(self.workflow.stages) or "for_each" not in self.workflow.stages[self.index]:
            return "", "", ""
        items = split_items(self.outputs[self.workflow.stages[self.index]["for_each"]])
        id_, text = items[self.item]
        return id_, text, f" {id_} ({self.item + 1} of {len(items)})"

    def _prompt(self, stage: dict) -> str:
        return _fill(stage["prompt"], {**self.outputs, "item": self._current_item()[1]})

    def _run_stages(self) -> None:
        stages = self.workflow.stages
        while self.index < len(stages):
            stage = stages[self.index]
            label = stage["id"] + self._current_item()[2]
            self.say(f"\n=== {label} ({'agent: ' + stage['agent'] if 'agent' in stage else 'no agent'}) ===")
            if stage["type"] == "write":
                passed, output = True, self._write_stage(stage)
            elif stage["type"] == "test":
                passed, output = self._test_stage(stage)
            else:
                passed, output = self._review_stage(stage)
            if not passed:
                self._record(type=f"{stage['type']}_failed", stage=stage["id"], output=output)
                tries = self.failures[stage["id"]]
                if tries >= stage["max_tries"]:
                    raise StageFailed(f"{label}: still failing after {tries} tries")
                self.say(f"gate: FAILED (try {tries} of {stage['max_tries']}) - back to {stage['on_fail']}")
                continue
            self._record(type="stage_passed", stage=stage["id"], output=output)
            self.say("gate: passed")
        self._record(type="finished")

    def _ask(self, stage: dict, messages: list) -> str:
        profile = self.workflow.profiles[stage["id"]]
        answer = run_turn(self.client_for(profile.provider), self.broker, profile, messages, self.use_fallbacks)
        last_line = answer.rsplit("\n", 1)[-1]
        if last_line.startswith("[stopped:"):  # declined, refused, or out of turns or tokens: work is unfinished
            raise StageFailed(f"{stage['id']}: {last_line}")
        return answer

    def _write_stage(self, stage: dict) -> str:
        """Return the stage's output, or raise StageFailed if a gate is not met."""
        # A fresh conversation each time: stages share only the outputs named in their prompts.
        messages = [{"role": "user", "content": self._prompt(stage)}]
        before = len(self.broker.ctx.written)
        try:
            self.say(self._ask(stage, messages))
        finally:  # also when the API fails or you press Ctrl+C part-way
            # What the write tool really did, sub-agents included; not what a model says it did.
            written = list(dict.fromkeys(self.broker.ctx.written[before:]))
            if written:
                self._record(type="files_written", stage=stage["id"], files=written)
        if not written:
            raise StageFailed(f"{stage['id']}: no file was written")
        output = "\n".join(f"- {f}" for f in self.files[stage["id"]])

        if "must_write" in stage:
            target = safe_path(self.broker.ctx, stage["must_write"])
            if target.relative_to(self.broker.ctx.root).as_posix() not in written:
                raise StageFailed(f"{stage['id']}: {stage['must_write']} was not written")
            output = target.read_text(encoding="utf-8")
            if not output.strip():
                raise StageFailed(f"{stage['id']}: {stage['must_write']} is empty")
        if stage.get("split"):
            try:
                split_items(output)
            except ValueError as exc:
                raise StageFailed(f"{stage['id']}: {exc}") from None
        if stage.get("approval") and not self.approve(stage.get("must_write", "files written"), output):
            raise StageFailed(f"{stage['id']}: you did not approve it")
        return output  # later stages get exactly the text that was approved

    def _test_stage(self, stage: dict) -> tuple[bool, str]:
        """The test gate: the test run's own result decides, with no model involved."""
        output, failed = self.broker.invoke(_ENGINE, "tests_run", {})
        if failed and output == DECLINED:
            raise StageFailed(f"{stage['id']}: you declined to run the tests")
        if failed and output.startswith(POLICY_DENIED):  # the code is not at fault, so don't send it back
            raise StageFailed(f"{stage['id']}: {output}")
        self.say(output)
        return not failed, output

    def _review_stage(self, stage: dict) -> tuple[bool, str]:
        prompt = f"{self._prompt(stage)}\n\n{_REVIEW_FORMAT}"
        messages = [{"role": "user", "content": prompt}]
        for _ in range(REVIEW_REPLIES):
            try:
                review = _parse_review(self._ask(stage, messages))
            except ValueError as exc:
                messages.append({"role": "user", "content": f"Invalid review: {exc}. {_REVIEW_FORMAT}"})
                continue
            self.say(_describe(review))
            return review_passes(review, stage["min_score"]), _describe(review)
        raise StageFailed(f"{stage['id']}: the reviewer never gave a valid review")
