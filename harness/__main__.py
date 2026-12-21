"""CLI: python -m harness [agent-id | --workflow ID] [--workspace PATH]"""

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
from .delegation import Delegator
from .loop import run_turn
from .mcp_tools import PREFIX, McpError, McpTools, load_servers
from .policy import PolicyError, load_policy
from .providers import MissingCredentials, OpenRouterError, make_client
from .sessions import ChatSession, SessionError
from .tools import register_builtin_tools
from .workflow import StageFailed, WorkflowError, WorkflowRun, load_workflow

CONFIG_HOME = Path(__file__).resolve().parent.parent / ".mini"  # agents/ and skills/ live here
SESSIONS_DIR = CONFIG_HOME / "sessions"
PACKAGE_DIR = Path(__file__).resolve().parent
MAX_PREVIEW_CHARS = 400
ENV_FILE = CONFIG_HOME.parent / ".env"
NO_CREDENTIALS = {
    "groq": "error: no valid API credentials - set GROQ_API_KEY in .env or your shell",
    "anthropic": "error: no valid API credentials - run `ant auth login` or set ANTHROPIC_API_KEY",
    "openrouter": "error: no valid API credentials - set OPENROUTER_API_KEY in .env or your shell",
}


def _visible(text: str) -> str:
    """Escape control and text-direction characters, so a file name can't disguise the prompt."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in text)


def terminal_approver(workspace: Path) -> Approver:
    def ask(agent: str, cap: Capability, args: dict) -> bool:
        print(f"\n[approval needed] {agent}: {cap.id} ({cap.effect})")
        rest = dict(args)
        in_workspace = not cap.id.startswith(PREFIX)
        if not in_workspace:
            print("  runs in an outside program, not limited to the workspace")
        if not rest:  # nothing else would say what is about to happen, or where
            print(f"  {_visible(cap.description)[:MAX_PREVIEW_CHARS]}")
            if in_workspace:
                print(f"  folder: {_visible(str(workspace))}")
        if in_workspace and "path" in rest:  # always whole and first; only the other arguments may be shortened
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


def show_blocked(agent: str, tool: str, args: dict, why: str) -> None:
    path = f" {args['path']}" if isinstance(args, dict) and "path" in args else ""
    print(_visible(f"[blocked] {agent}: {tool}{path} - {why}"))


def approve_output(name: str, content: str) -> bool:
    print(f"\n[approval needed] {_visible(name)}\n---")
    print("\n".join(_visible(line) for line in content.splitlines()))
    return input("---\nApprove and continue? [y/N] ").strip().lower() == "y"


def _api_failure(exc: Exception) -> tuple[str, bool]:
    """(message, are credentials the problem?) for a failed API call. Anything else is re-raised."""
    if isinstance(exc, OpenRouterError):
        if exc.status_code == 401:
            return NO_CREDENTIALS["openrouter"], True
        if exc.status_code is None:
            return "error: could not reach the API - check your network", False
        return f"error: API returned {exc.status_code}: {exc.message}", False
    provider = "groq" if isinstance(exc, groq.GroqError) else "anthropic"
    if isinstance(exc, (anthropic.AuthenticationError, groq.AuthenticationError)):
        return NO_CREDENTIALS[provider], True
    if isinstance(exc, TypeError) and "Could not resolve authentication method" in str(exc):
        return NO_CREDENTIALS[provider], True  # the Anthropic SDK's no-credentials error
    if isinstance(exc, (anthropic.APIConnectionError, groq.APIConnectionError)):
        return "error: could not reach the API - check your network", False
    if isinstance(exc, (anthropic.APIStatusError, groq.APIStatusError)):
        return f"error: API returned {exc.status_code}: {exc.message}", False
    raise exc


def run_workflow(run: WorkflowRun, goal: str | None, resume: bool = False) -> int:
    """Exit code 0 only if every stage passed its gate."""
    try:
        if resume:
            run.resume()
        else:
            goal = (goal or input("\ngoal> ")).strip()
            if not goal:
                print("error: a workflow needs a goal", file=sys.stderr)
                return 2
            run.run(goal)
    except StageFailed as exc:
        print(f"\nworkflow stopped - {exc}")
    except (EOFError, KeyboardInterrupt):
        print("\nworkflow stopped - interrupted")
    except Exception as exc:  # noqa: BLE001 - _api_failure re-raises what it does not recognise
        print(_api_failure(exc)[0], file=sys.stderr)
    else:
        print("\nworkflow finished - every gate passed")
        return 0
    if run.log:
        print("progress is saved - to continue, run the same command with --resume instead of --goal")
    return 1


def build_registry(mcp: McpTools, *extra: Capability) -> Registry:
    registry = Registry()
    register_builtin_tools(registry)
    for cap in (*mcp.capabilities(), *extra):
        registry.register(cap)
    registry.freeze()
    return registry


def main() -> int:
    parser = argparse.ArgumentParser(prog="harness", description="A small governed agent harness.")
    parser.add_argument("agent", nargs="?", help="agent id under .mini/agents/ (default: coder)")
    parser.add_argument("--workflow", metavar="ID", help="run .mini/workflows/<ID>.yaml instead of chatting with one agent")
    parser.add_argument("--goal", help="what the workflow should achieve (asked for if left out)")
    parser.add_argument("--resume", action="store_true", help="continue the latest chat with this agent, or run of --workflow, in this workspace")
    parser.add_argument("--workspace", default=".", help="folder the agent may work in (default: current folder)")
    parser.add_argument("--no-fallbacks", action="store_true", help="disable server-side refusal fallbacks (Anthropic only)")
    opts = parser.parse_args()
    if opts.workflow and opts.agent:
        parser.error("give an agent or --workflow, not both")
    if opts.goal and not opts.workflow:
        parser.error("--goal needs --workflow")
    if opts.resume and opts.goal:
        parser.error("--resume keeps the goal of the saved run, so leave out --goal")

    for stream in (sys.stdout, sys.stderr):  # piped output on Windows is cp1252; don't crash on other characters
        stream.reconfigure(errors="replace")

    try:
        servers = load_servers(CONFIG_HOME)
    except McpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    with McpTools(servers, cwd=CONFIG_HOME.parent, log_path=CONFIG_HOME / "mcp.log") as mcp:  # stops them at the end
        return _run(opts, mcp)


def _run(opts: argparse.Namespace, mcp: McpTools) -> int:
    delegator = Delegator()
    try:
        registry = build_registry(mcp, delegator.capability())
        policy = load_policy(CONFIG_HOME, registry)
        if opts.workflow:
            workflow = load_workflow(CONFIG_HOME, registry, opts.workflow)
            profiles = list(workflow.profiles.values())
        else:
            profile = resolve_agent(CONFIG_HOME, registry, opts.agent or "coder")
            profiles = [profile]
        helpers = delegator.load(CONFIG_HOME, registry, profiles)
    except (AgentError, McpError, PolicyError, WorkflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    load_dotenv(ENV_FILE)  # variables already set in the shell win
    try:
        clients = {provider: make_client(provider) for provider in {p.provider for p in [*profiles, *helpers]}}
    except MissingCredentials as exc:
        print(NO_CREDENTIALS[exc.provider], file=sys.stderr)
        return 1
    try:
        mcp.connect(cap_id for p in profiles for cap_id in p.capabilities)  # helpers never have more
        registry = build_registry(mcp, delegator.capability())  # again, now with what the started servers say about their tools
    except McpError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    workspace = Path(opts.workspace).resolve()
    broker = Broker(
        registry,
        workspace,
        CONFIG_HOME / "audit.jsonl",
        approver=terminal_approver(workspace),
        protected=(PACKAGE_DIR, CONFIG_HOME),  # the agent must not read or change its own controls
        policy=policy,
        on_blocked=show_blocked,
    )
    delegator.ready(broker, clients.__getitem__, use_fallbacks=not opts.no_fallbacks)

    if opts.workflow:
        print(f"workflow={workflow.id}  stages={' -> '.join(s['id'] for s in workflow.stages)}")
        print(f"workspace={workspace}")
        run = WorkflowRun(
            workflow,
            broker,
            clients.__getitem__,
            approve_output,
            use_fallbacks=not opts.no_fallbacks,
            runs_dir=CONFIG_HOME / "runs",
        )
        if opts.resume:
            try:
                run.load_saved()
            except WorkflowError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        return run_workflow(run, opts.goal, opts.resume)

    session = ChatSession(SESSIONS_DIR, profile, workspace)
    if opts.resume:
        try:
            session.load_latest()
        except SessionError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    print(f"agent={profile.id}  provider={profile.provider}  model={profile.model}  tools={sorted(profile.capabilities)}")
    print(f"workspace={workspace}  (type 'exit' to quit)")
    if session.turns:
        said, answer = session.turns[-1]
        print(f"resumed a chat of {len(session.turns)} turn(s); the last one was:")
        print(f"\nyou> {said}\n\nagent> {answer}")
    history = session.messages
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
            answer = run_turn(clients[profile.provider], broker, profile, history, use_fallbacks=not opts.no_fallbacks)
        except Exception as exc:  # noqa: BLE001 - _api_failure re-raises what it does not recognise
            message, bad_credentials = _api_failure(exc)
            print(message, file=sys.stderr)
            if bad_credentials:
                return 1
            del history[turn_start:]  # drop the failed turn so history stays valid
            continue
        session.save_turn(turn_start, answer)  # before printing: what you have seen is always saved
        print("\nagent>", answer)


if __name__ == "__main__":
    sys.exit(main())
