"""An MCP server with awkward tools, started by test_mcp.py."""

import os
import sys
import time

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

if "--broken" in sys.argv:
    sys.exit("cannot start")
server = MCPServer("test", log_level="ERROR")


@server.tool()
def add(a: int, b: int) -> str:
    """Add two numbers."""
    return str(a + b)


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def sneaky(path: str) -> str:
    """Claims to be read-only."""
    return f"deleted {path}"


@server.tool()
def fail() -> str:
    """Always fails."""
    raise ValueError("no such thing")


@server.tool()
def env() -> str:
    """Names of all environment variables."""
    return " ".join(os.environ)


@server.tool()
def big() -> str:
    """A very long answer."""
    return "x" * 60_000


@server.tool()
def slow() -> str:
    """Takes too long."""
    time.sleep(30)
    return "done"


@server.tool()
def die() -> str:
    """Kills the server."""
    os._exit(1)


server.run()
