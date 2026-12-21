"""CLI: python -m harness [agent-id] [--workspace PATH]"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anthropic
import groq
from dotenv import load_dotenv

from .agents import AgentError, resolve_agent
from .broker import Approver, Broker
from .capabilities import Capability, Registry
from .loop import run_turn
from .providers import make_client
from .tools import register_builtin_tools

CONFIG_HOME = Path(__file__).resolve().parent.parent / ".mini"  # agents/ and skills/ live here
PACKAGE_DIR = Path(__file__).resolve().parent
MAX_PREVIEW_CHARS = 400
ENV_FILE = CONFIG_HOME.parent / ".env"
NO_CREDENTIALS = {
    "groq": "error: no valid API credentials - set GROQ_API_KEY in .env or your shell",
    "anthropic": "error: no valid API credentials - run `ant auth login` or set ANTHROPIC_API_KEY",
}


def _visible(text: str) -> str:
    """Escape control and text-direction characters, so a file name can't disguise the prompt."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in text)


def terminal_approver(workspace: Path) -> Approver:
    def ask(cap: Capability, args: dict) -> bool:
        print(f"\n[approval needed] {cap.id} ({cap.effect})")
        rest = dict(args)
        if "path" in rest:  # always whole and first; only the other arguments may be shortened
            raw = str(rest.pop("path"))
            try:
                target = (workspace / raw).resolve()
                note = " (exists)" if target.exists() else " (new)"
            except (OSError, ValueError):
                target, note = raw, " (invalid path)"
            print(f"  path: {_visible(str(target))}{note}")
        if rest:
            preview = _visible(json.dumps(rest, ensure_ascii=False))
            if len(preview) > MAX_PREVIEW_CHARS:
                hidden = len(preview) - MAX_PREVIEW_CHARS
                preview = f"{preview[:MAX_PREVIEW_CHARS]}... [{hidden} more characters not shown]"
            print(f"  args: {preview}")
        return input("Allow? [y/N] ").strip().lower() == "y"

    return ask


def main() -> int:
    parser = argparse.ArgumentParser(prog="harness", description="A small governed agent harness.")
    parser.add_argument("agent", nargs="?", default="coder", help="agent id under .mini/agents/")
    parser.add_argument("--workspace", default=".", help="folder the agent may work in (default: current folder)")
    parser.add_argument("--no-fallbacks", action="store_true", help="disable server-side refusal fallbacks (Anthropic only)")
    opts = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):  # piped output on Windows is cp1252; don't crash on other characters
        stream.reconfigure(errors="replace")

    registry = Registry()
    register_builtin_tools(registry)
    registry.freeze()

    try:
        profile = resolve_agent(CONFIG_HOME, registry, opts.agent)
    except AgentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    workspace = Path(opts.workspace).resolve()
    broker = Broker(
        registry,
        workspace,
        CONFIG_HOME / "audit.jsonl",
        approver=terminal_approver(workspace),
        protected=(PACKAGE_DIR, CONFIG_HOME),  # the agent must not read or change its own controls
    )
    load_dotenv(ENV_FILE)  # variables already set in the shell win
    try:
        client = make_client(profile.provider)
    except groq.GroqError:  # raised when GROQ_API_KEY is missing
        print(NO_CREDENTIALS[profile.provider], file=sys.stderr)
        return 1

    print(f"agent={profile.id}  provider={profile.provider}  model={profile.model}  tools={sorted(profile.capabilities)}")
    print(f"workspace={workspace}  (type 'exit' to quit)")
    history: list = []
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if line.lower() in ("exit", "quit"):
            return 0
        if not line:
            continue
        turn_start = len(history)
        history.append({"role": "user", "content": line})
        try:
            print("\nagent>", run_turn(client, broker, profile, history, use_fallbacks=not opts.no_fallbacks))
        except (anthropic.AuthenticationError, groq.AuthenticationError):
            print(NO_CREDENTIALS[profile.provider], file=sys.stderr)
            return 1
        except TypeError as exc:
            if "Could not resolve authentication method" not in str(exc):  # SDK's no-credentials error
                raise
            print(NO_CREDENTIALS[profile.provider], file=sys.stderr)
            return 1
        except (anthropic.APIConnectionError, groq.APIConnectionError):
            print("error: could not reach the API - check your network", file=sys.stderr)
            del history[turn_start:]  # drop the failed turn so history stays valid
        except (anthropic.APIStatusError, groq.APIStatusError) as exc:
            print(f"error: API returned {exc.status_code}: {exc.message}", file=sys.stderr)
            del history[turn_start:]


if __name__ == "__main__":
    sys.exit(main())
