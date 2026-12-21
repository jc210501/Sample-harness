"""A tiny MCP server for trying things out: notes kept in one text file, one per line.

The harness starts it (see .mini/mcp.yaml) and talks to it over stdin and stdout, so never print() here.
"""

import sys
from pathlib import Path

from mcp.server import MCPServer

FILE = Path(sys.argv[1])
server = MCPServer("notes", log_level="WARNING")


def _read() -> list[str]:
    return FILE.read_text(encoding="utf-8").splitlines() if FILE.exists() else []


@server.tool()
def list_notes() -> str:
    """List all saved notes."""
    return "\n".join(f"{i}. {note}" for i, note in enumerate(_read(), 1)) or "(no notes)"


@server.tool()
def add_note(text: str) -> str:
    """Save one note."""
    note = " ".join(text.split())
    FILE.write_text("\n".join([*_read(), note]) + "\n", encoding="utf-8")
    return f"saved: {note}"


@server.tool()
def clear_notes() -> str:
    """Delete every note."""
    FILE.unlink(missing_ok=True)
    return "all notes deleted"


if __name__ == "__main__":
    server.run()
