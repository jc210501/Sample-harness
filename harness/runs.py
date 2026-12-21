"""Saved workflow runs: one append-only file of events per run. Resuming means replaying them."""

from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path


class RunLog:
    """Events are only ever added at the end, one JSON object per line, as each step completes."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def create(cls, folder: Path) -> RunLog:
        folder.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")  # so names sort by age
        path = folder / f"{now}-{secrets.token_hex(2)}.jsonl"
        path.touch(exist_ok=False)
        return cls(path)

    @classmethod
    def latest(cls, folder: Path, workflow: str, workspace: str) -> RunLog | None:
        """The newest run of this workflow in this workspace, finished or not."""
        for path in sorted(folder.glob("*.jsonl"), reverse=True):
            log = cls(path)
            first = next(iter(log.events()), {})
            if (first.get("workflow"), first.get("workspace")) == (workflow, workspace):
                return log
        return None

    def append(self, event: dict) -> None:
        with self.path.open("ab") as f:
            f.write(json.dumps(event).encode("utf-8") + b"\n")

    def events(self) -> list[dict]:
        whole, _, _ = self.path.read_bytes().rpartition(b"\n")  # a crash can leave half a last line
        return [json.loads(line) for line in whole.splitlines()]

    def drop_partial_line(self) -> None:
        """Cut off a half-written last line, so the next event starts on a line of its own."""
        data = self.path.read_bytes()
        if data and not data.endswith(b"\n"):
            with self.path.open("r+b") as f:
                f.truncate(data.rfind(b"\n") + 1)
