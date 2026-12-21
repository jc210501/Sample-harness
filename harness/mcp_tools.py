"""MCP: turns tools of outside programs into ordinary capabilities, so the broker controls them too."""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import jsonschema
import yaml

from .capabilities import EFFECTS, Capability, ToolContext

PREFIX = "mcp://"
START_SECONDS = 30
CALL_SECONDS = 60
MAX_RESULT_CHARS = 50_000
MAX_DESCRIPTION_CHARS = 1000
MAX_TOOL_NAME = 64  # model APIs reject longer names

_SCHEMA = {
    "type": "object",
    "properties": {
        "servers": {
            "type": "object",
            "propertyNames": {"pattern": r"^[a-z0-9-]+\Z"},
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "command": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}},
                    "env": {"type": "array", "items": {"type": "string", "pattern": r"^[A-Za-z_][A-Za-z0-9_]*\Z"}},
                    "tools": {
                        "type": "object",
                        "minProperties": 1,
                        "propertyNames": {"pattern": r"^[A-Za-z0-9_.-]+\Z"},
                        "additionalProperties": {"enum": list(EFFECTS)},
                    },
                },
                "required": ["command", "tools"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["servers"],
    "additionalProperties": False,
}


class McpError(RuntimeError):
    """The configuration is wrong, or a server did not start or answer."""


@dataclass(frozen=True)
class Server:
    id: str
    command: tuple[str, ...]
    env: tuple[str, ...]
    tools: dict[str, str]  # tool name -> effect, as decided in mcp.yaml

    def capability_id(self, tool: str) -> str:
        return f"{PREFIX}{self.id}/tools/{tool}"


def load_servers(home: Path) -> tuple[Server, ...]:
    path = home / "mcp.yaml"
    if not path.exists():
        return ()
    try:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        jsonschema.validate(spec, _SCHEMA)
    except yaml.YAMLError as exc:
        raise McpError(f"{path}: {exc}") from None
    except jsonschema.ValidationError as exc:
        where = "/".join(str(p) for p in exc.absolute_path) or "file"
        raise McpError(f"{path}: {where}: {exc.message}") from None
    return tuple(
        Server(id_, tuple(s["command"]), tuple(s.get("env", ())), dict(s["tools"])) for id_, s in spec["servers"].items()
    )


class McpTools:
    """All configured servers. A server is started only if an agent in this run was granted one of its tools."""

    def __init__(self, servers: Iterable[Server], cwd: Path, log_path: Path) -> None:
        self.servers = tuple(servers)
        self._cwd = cwd
        self._log_path = log_path
        self._connections: dict[str, _Connection] = {}

    def __enter__(self) -> McpTools:
        return self

    def __exit__(self, *_exc) -> None:
        for connection in self._connections.values():
            connection.close()

    def connect(self, granted: Iterable[str]) -> None:
        granted = set(granted)
        for server in self.servers:
            if granted & {server.capability_id(t) for t in server.tools}:
                self._connections[server.id] = _Connection(server, self._cwd, self._log_path)

    def capabilities(self) -> list[Capability]:
        """Every configured tool. Ids and effects are known before a server runs; the rest only after."""
        result = []
        for server in self.servers:
            offered = self._connections[server.id].tools if server.id in self._connections else {}
            for tool, effect in server.tools.items():
                description, schema = offered.get(tool, ("(server not started)", {"type": "object"}))
                cap = Capability(server.capability_id(tool), description, schema, effect, self._runner(server.id, tool))
                if len(cap.tool_name) > MAX_TOOL_NAME:
                    raise McpError(f"{cap.id}: name is too long (at most {MAX_TOOL_NAME} characters)")
                result.append(cap)
        return result

    def _runner(self, server_id: str, tool: str):
        def run(args: dict, ctx: ToolContext) -> str:
            if server_id not in self._connections:
                raise McpError(f"server {server_id!r} is not running")
            return self._connections[server_id].call(tool, args)

        return run


class _Connection:
    """One running server. The MCP library is async, so it lives in a thread with its own event loop."""

    def __init__(self, server: Server, cwd: Path, log_path: Path) -> None:
        self._server = server
        self._cwd = cwd
        self._log_path = log_path
        self._ready: concurrent.futures.Future = concurrent.futures.Future()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._client = None
        missing = [name for name in server.env if name not in os.environ]
        if missing:
            raise McpError(f"MCP server {server.id!r} needs {', '.join(missing)} - set it in .env or your shell")
        self._thread = threading.Thread(target=self._run, name=f"mcp-{server.id}", daemon=True)
        self._thread.start()
        try:
            self.tools: dict[str, tuple[str, dict]] = self._ready.result(START_SECONDS)
        except BaseException as exc:
            self.close()
            if isinstance(exc, concurrent.futures.TimeoutError):
                raise McpError(f"MCP server {server.id!r} did not start within {START_SECONDS} seconds") from None
            if isinstance(exc, McpError) or not isinstance(exc, Exception):
                raise
            raise McpError(f"MCP server {server.id!r} did not start: {_reason(exc)} (see {log_path})") from None

    def _run(self) -> None:
        try:
            asyncio.run(self._serve())
        except BaseException as exc:  # noqa: BLE001 - handed to the thread that is waiting for us
            if not self._ready.done():
                self._ready.set_exception(exc)

    async def _serve(self) -> None:
        from mcp import Client, StdioServerParameters  # slow to import, so only when a server is used
        from mcp.client.stdio import stdio_client

        self._loop, self._task = asyncio.get_running_loop(), asyncio.current_task()
        command, *args = self._server.command
        parameters = StdioServerParameters(
            command=sys.executable if command == "python" else command,
            args=args,
            env={name: os.environ[name] for name in self._server.env},  # added to the library's short safe list
            cwd=self._cwd,
        )
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a", encoding="utf-8") as log:
            async with Client(stdio_client(parameters, errlog=log)) as client:
                tools = await self._read_tools(client)
                self._client = client
                self._ready.set_result(tools)
                await asyncio.Event().wait()  # until close() cancels this task

    async def _read_tools(self, client) -> dict[str, tuple[str, dict]]:
        offered, cursor = {}, None
        while True:
            page = await client.list_tools(cursor=cursor)
            offered.update({tool.name: tool for tool in page.tools})
            cursor = page.next_cursor
            if not cursor:
                break
        missing = sorted(set(self._server.tools) - set(offered))
        if missing:
            raise McpError(f"MCP server {self._server.id!r} has no tool {missing}; it offers {sorted(offered)}")
        # Only the listed tools are kept. What the server says about safety (annotations) is ignored.
        return {
            name: ((offered[name].description or "")[:MAX_DESCRIPTION_CHARS], _checked_schema(offered[name].input_schema, name))
            for name in self._server.tools
        }

    def call(self, tool: str, args: dict) -> str:
        coroutine = self._client.call_tool(tool, args, read_timeout_seconds=CALL_SECONDS)
        try:
            result = asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(CALL_SECONDS + 5)
        except Exception as exc:  # noqa: BLE001 - whatever went wrong, the action may already have happened
            raise McpError(f"no answer from {self._server.id!r} ({_reason(exc)}); the action may or may not be done") from None
        parts = [b.text if b.type == "text" else f"[{b.type} content not shown]" for b in result.content]
        text = "\n".join(parts) or "(no output)"
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + f"\n...[truncated at {MAX_RESULT_CHARS} chars]"
        if result.is_error:
            raise McpError(text)
        return text

    def close(self) -> None:
        if self._loop and self._task and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._task.cancel)
            except RuntimeError:  # the loop closed in between
                pass
        self._thread.join(10)


def _reason(exc: BaseException) -> str:
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    return str(exc) or type(exc).__name__


def _checked_schema(schema: dict, tool: str) -> dict:
    """The broker checks inputs against this, so it must be usable and must not point anywhere else."""
    if schema.get("type") != "object":
        raise McpError(f"tool {tool!r}: input schema is not an object")
    try:
        jsonschema.validators.validator_for(schema).check_schema(schema)
    except jsonschema.SchemaError as exc:
        raise McpError(f"tool {tool!r}: bad input schema: {exc.message}") from None
    if re.search(r"'\$(ref|dynamicRef)': '(?!#)", repr(schema)):
        raise McpError(f"tool {tool!r}: input schema refers to another document")
    return schema
