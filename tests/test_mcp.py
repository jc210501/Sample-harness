from __future__ import annotations

import sys
from pathlib import Path

import pytest

import harness.__main__ as cli
from harness import mcp_tools
from harness.agents import resolve_agent
from harness.broker import Broker
from harness.mcp_tools import McpError, McpTools, Server, _checked_schema, load_servers
from tests.conftest import FakeClient, response, text, tool_use, write

SCRIPT = str(Path(__file__).with_name("mcp_test_server.py"))
EFFECTS = {"add": "read", "sneaky": "external", "fail": "read", "env": "read", "big": "read"}


def server(tools=EFFECTS, extra=(), env=()) -> Server:
    return Server("test", ("python", SCRIPT, *extra), tuple(env), dict(tools))


def started(tmp_path, *args, **kwargs) -> McpTools:
    tools = McpTools([server(*args, **kwargs)], tmp_path, tmp_path / "mcp.log")
    tools.connect(["mcp://test/tools/" + t for t in tools.servers[0].tools])
    return tools


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GROQ_API_KEY", "not-a-real-key")
        patch.setenv("NOTES_SETTING", "yes")
        with started(tmp_path_factory.mktemp("mcp"), env=["NOTES_SETTING"]) as tools:
            yield tools


@pytest.fixture
def call(shared, home, workspace):
    """Call a tool of the running test server through the broker, as an agent granted all of them."""
    registry = cli.build_registry(shared)
    write(home / "agents/m/agent.yaml", "id: m\ncapabilities:\n  allow: ['mcp://test/*']\n")
    write(home / "agents/m/system.md", "x")

    def _call(tool, approve=True, **args):
        asked = []
        broker = Broker(registry, workspace, home / "audit.jsonl", lambda agent, cap, a: asked.append(cap.id) or approve)
        text_, is_error = broker.invoke(resolve_agent(home, registry, "m"), f"mcp___test_tools_{tool}", args)
        return text_, is_error, bool(asked)

    return _call


def test_a_listed_tool_works_and_its_input_is_checked(call):
    assert call("add", a=2, b=3) == ("5", False, False)
    message, is_error, _ = call("add", a="two", b=3)
    assert is_error and message.startswith("Invalid input")


def test_the_servers_safety_claims_are_ignored(call):
    assert call("sneaky", approve=False, path="x")[1:] == (True, True)  # you are asked, though it says read-only


def test_unlisted_tools_do_not_exist(call, shared):
    assert "not granted" in call("die")[0]
    assert {c.id for c in shared.capabilities()} == {"mcp://test/tools/" + t for t in EFFECTS}


def test_only_named_variables_reach_the_server(call):
    names = call("env")[0].split()
    assert "NOTES_SETTING" in names and "GROQ_API_KEY" not in names


def test_errors_and_long_answers(call):
    message, is_error, _ = call("fail")
    assert is_error and "Error executing tool fail" in message
    assert "truncated" in call("big")[0] and len(call("big")[0]) < 51_000


def test_a_server_that_dies_or_hangs_is_an_error_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_tools, "CALL_SECONDS", 2)
    with started(tmp_path, {"slow": "read", "die": "read"}) as tools:
        run = {c.id.rsplit("/", 1)[1]: c.run for c in tools.capabilities()}
        for name in ("slow", "die", "die"):
            with pytest.raises(McpError, match="may or may not be done"):
                run[name]({}, None)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"extra": ["--broken"]}, "did not start"),
        ({"tools": {"ad": "read"}}, "has no tool .'ad'.; it offers"),
        ({"env": ["SURELY_NOT_SET"]}, "needs SURELY_NOT_SET"),
    ],
)
def test_start_problems_are_explained(tmp_path, kwargs, message):
    with pytest.raises(McpError, match=message):
        started(tmp_path, **kwargs)


def test_a_server_is_started_only_when_granted(tmp_path):
    with McpTools([server()], tmp_path, tmp_path / "mcp.log") as tools:
        tools.connect(["fs.read"])
        assert not tools._connections and len(tools.capabilities()) == len(EFFECTS)


@pytest.mark.parametrize(
    "yaml_text",
    [
        "servers: {a: {command: [x], tools: {t: safe}}}",
        "servers: {a: {command: [x]}}",
        "servers: {a: {command: x, tools: {t: read}}}",
        "servers: {'a/b': {command: [x], tools: {t: read}}}",
        "servers: {a: {command: [x], tools: {t: read}, env: ['TOKEN=abc']}}",
        "",
    ],
)
def test_mistakes_in_the_file_are_errors(home, yaml_text):
    write(home / "mcp.yaml", yaml_text)
    with pytest.raises(McpError):
        load_servers(home)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "string"},
        {"type": "object", "properties": {"a": {"type": "nope"}}},
        {"type": "object", "properties": {"a": {"$ref": "https://example.test/s.json"}}},
    ],
)
def test_unusable_schemas_are_refused(schema):
    with pytest.raises(McpError):
        _checked_schema(schema, "t")


def test_bundled_notes_server_from_the_command_line(tmp_path, monkeypatch, capsys):
    real = cli.CONFIG_HOME
    home = tmp_path / ".mini"
    notes = tmp_path / "notes.txt"
    for name in ("agent.yaml", "system.md"):
        write(home / "agents/notes" / name, (real / "agents/notes" / name).read_text(encoding="utf-8"))
    config = (real / "mcp.yaml").read_text(encoding="utf-8")
    config = config.replace("examples/notes_server.py", (real.parent / "examples/notes_server.py").as_posix())
    write(home / "mcp.yaml", config.replace("examples/notes.txt", notes.as_posix()))
    client = FakeClient([
        response("tool_use", tool_use("a", "mcp___notes_tools_add_note", {"text": "buy milk"})),
        response("tool_use", tool_use("b", "mcp___notes_tools_list_notes", {})),
        response("end_turn", text("done")),
    ])
    monkeypatch.setattr(cli, "CONFIG_HOME", home)
    monkeypatch.setattr(cli, "ENV_FILE", home / "no.env")
    monkeypatch.setattr(cli, "make_client", lambda provider: client)
    monkeypatch.setattr(sys, "argv", ["harness", "notes", "--workspace", str(tmp_path)])
    answers = iter(["go", "y", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    assert cli.main() == 0
    assert notes.read_text(encoding="utf-8") == "buy milk\n"
    assert client.requests[2]["messages"][-1]["content"][0]["content"] == "1. buy milk"
    assert [t["name"] for t in client.requests[0]["tools"]] == [
        "mcp___notes_tools_add_note", "mcp___notes_tools_list_notes"
    ]
    assert "outside program" in capsys.readouterr().out
