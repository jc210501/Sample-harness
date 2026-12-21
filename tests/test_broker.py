from __future__ import annotations

import json

from harness.agents import resolve_agent
from harness.broker import redact


def audit_lines(home):
    return [json.loads(line) for line in (home / "audit.jsonl").read_text(encoding="utf-8").splitlines()]


def test_read_runs_without_approval(home, registry, make_broker):
    out, err = make_broker(approve=False).invoke(resolve_agent(home, registry, "reader"), "fs_read", {"path": "README.md"})
    assert (out, err) == ("hello world", False)
    assert audit_lines(home)[-1]["decision"] == "allow"


def test_ungranted_tool_is_denied(home, registry, make_broker, workspace):
    out, err = make_broker(approve=True).invoke(
        resolve_agent(home, registry, "reader"), "fs_write", {"path": "x.txt", "content": "hi"}
    )
    assert err and "not granted" in out
    assert not (workspace / "x.txt").exists()


def test_write_needs_approval_and_refusal_blocks_it(home, registry, make_broker, workspace):
    out, err = make_broker(approve=False).invoke(
        resolve_agent(home, registry, "coder"), "fs_write", {"path": "x.txt", "content": "hi"}
    )
    assert err and "declined" in out
    assert not (workspace / "x.txt").exists()
    assert audit_lines(home)[-1]["decision"] == "denied-by-user"


def test_approved_write_runs(home, registry, make_broker, workspace):
    out, err = make_broker(approve=True).invoke(
        resolve_agent(home, registry, "coder"), "fs_write", {"path": "sub/x.txt", "content": "hi"}
    )
    assert not err
    assert (workspace / "sub/x.txt").read_text(encoding="utf-8") == "hi"


def test_invalid_input_is_rejected_before_running(home, registry, make_broker):
    out, err = make_broker().invoke(resolve_agent(home, registry, "reader"), "fs_read", {"file": "README.md"})
    assert err and out.startswith("Invalid input")


def test_path_escape_is_blocked(home, registry, make_broker):
    out, err = make_broker().invoke(resolve_agent(home, registry, "reader"), "fs_read", {"path": "../../etc/passwd"})
    assert err and "escapes the workspace" in out


def test_unknown_tool_is_denied(home, registry, make_broker):
    out, err = make_broker().invoke(resolve_agent(home, registry, "reader"), "shell_exec", {"cmd": "rm -rf /"})
    assert err and "not granted" in out


def test_redaction_hides_secrets_but_keeps_other_fields():
    assert redact({"user": "a", "access_token": "x", "nested": [{"Password": "p"}]}) == {
        "user": "a",
        "access_token": "<redacted>",
        "nested": [{"Password": "<redacted>"}],
    }
