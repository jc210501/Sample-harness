from __future__ import annotations

import pytest

from harness.__main__ import terminal_approver


@pytest.fixture
def ask(registry, workspace, monkeypatch, capsys):
    def _ask(args, answer="n"):
        monkeypatch.setattr("builtins.input", lambda prompt="": answer)
        allowed = terminal_approver(workspace)("coder", registry.get("fs.write"), args)
        return allowed, capsys.readouterr().out.splitlines()

    return _ask


def test_full_path_comes_first_even_after_long_content(ask, workspace):
    path = "deep/" * 30 + "x.txt"
    _, lines = ask({"content": "A" * 5000, "path": path})
    assert lines[2] == f"  path: {(workspace / path).resolve()} (new)"
    assert lines[3].startswith("  args: ") and "more characters not shown" in lines[3]


def test_says_which_agent_is_asking(ask):
    _, lines = ask({"path": "a", "content": "x"})
    assert lines[1] == "[approval needed] coder: fs.write (write)"


def test_shows_real_target_and_that_it_exists(ask, workspace):
    _, lines = ask({"path": "docs/../README.md", "content": "x"})
    assert lines[2] == f"  path: {workspace / 'README.md'} (exists)"


def test_path_cannot_fake_prompt_lines(ask):
    _, lines = ask({"path": "evil\n  path: safe.txt\x1b[2K\u202e", "content": "x"})
    assert len(lines) == 4
    assert "\\n" in lines[2] and "\\x1b" in lines[2] and "\\u202e" in lines[2]


def test_invalid_path_does_not_crash(ask):
    _, lines = ask({"path": "a\0b", "content": "x"})
    assert "\\x00" in lines[2]


@pytest.mark.parametrize("answer, allowed", [("y", True), (" Y ", True), ("", False), ("n", False), ("yes please", False)])
def test_only_y_allows(ask, answer, allowed):
    assert ask({"path": "a", "content": "b"}, answer)[0] is allowed
