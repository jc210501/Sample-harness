"""Built-in tools. File tools are confined to the workspace root."""

from __future__ import annotations

from pathlib import Path

from . import testing
from .capabilities import Capability, Registry, ToolContext

MAX_READ_CHARS = 50_000
_ENV_TEMPLATES = (".env.example", ".env.sample", ".env.template")  # hold no real secrets


def safe_path(ctx: ToolContext, relative: str) -> Path:
    target = (ctx.root / relative).resolve()
    if not target.is_relative_to(ctx.root):
        raise PermissionError("path escapes the workspace")
    # Check the name as asked for AND where it really points, so a link can't hide either one.
    if _names_env_file(Path(relative)) or _names_env_file(target.relative_to(ctx.root)):
        raise PermissionError(".env files are blocked")
    if any(path_is_inside(target, folder) for folder in ctx.protected):
        raise PermissionError("the harness's own files are blocked")
    return target


def path_is_inside(path: Path, folder: Path) -> bool:
    """True if `path` is `folder` or anything below it. Both must be absolute."""
    parent = _plain_parts(folder)
    return _plain_parts(path)[: len(parent)] == parent


def _plain_parts(path: Path) -> tuple[str, ...]:
    """Path parts as Windows sees them: no case, no trailing dots or spaces, no ':stream' suffix."""
    names = path.relative_to(path.anchor).parts
    return (path.anchor.casefold(), *(n.split(":")[0].rstrip(". ").casefold() for n in names))


def _names_env_file(path: Path) -> bool:
    return any(
        name == ".env" or (name.startswith(".env.") and name not in _ENV_TEMPLATES) for name in _plain_parts(path)
    )


_PATH_SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string", "description": "Path relative to the workspace"}},
    "required": ["path"],
    "additionalProperties": False,
}

_WRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "Path relative to the workspace"},
        "content": {"type": "string", "description": "Full new file content"},
    },
    "required": ["path", "content"],
    "additionalProperties": False,
}


def _fs_list(args: dict, ctx: ToolContext) -> str:
    folder = safe_path(ctx, args["path"])
    entries = sorted(p.name + ("/" if p.is_dir() else "") for p in folder.iterdir())
    return "\n".join(entries) or "(empty directory)"


def _fs_read(args: dict, ctx: ToolContext) -> str:
    text = safe_path(ctx, args["path"]).read_text(encoding="utf-8")
    if len(text) > MAX_READ_CHARS:
        return text[:MAX_READ_CHARS] + f"\n...[truncated at {MAX_READ_CHARS} chars]"
    return text


def _fs_write(args: dict, ctx: ToolContext) -> str:
    target = safe_path(ctx, args["path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(args["content"], encoding="utf-8")
    ctx.written.append(target.relative_to(ctx.root).as_posix())
    return f"wrote {len(args['content'])} chars to {args['path']}"


def _tests_run(args: dict, ctx: ToolContext) -> str:
    return testing.run_pytest(ctx.root)


def register_builtin_tools(registry: Registry) -> None:
    registry.register(Capability("fs.list", "List entries in a workspace directory.", _PATH_SCHEMA, "read", _fs_list))
    registry.register(Capability("fs.read", "Read a UTF-8 text file from the workspace.", _PATH_SCHEMA, "read", _fs_read))
    registry.register(
        Capability("fs.write", "Create or overwrite a UTF-8 text file in the workspace.", _WRITE_SCHEMA, "write", _fs_write)
    )
    registry.register(
        Capability(
            "tests.run",
            "Run all tests in the workspace with pytest. This executes the code in the workspace.",
            {"type": "object", "properties": {}, "additionalProperties": False},
            "external",  # running code can do anything, so always ask first
            _tests_run,
        )
    )
