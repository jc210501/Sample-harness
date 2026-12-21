# Sample harness

A small, local, governed agent harness in Python. The model can only
*ask* for actions; every action goes through one broker that checks grants,
validates input, applies policy, asks you before risky actions, and writes a
redacted audit log.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
```

Credentials: the bundled agents run `qwen/qwen3.8-27b` on Groq. Put your key in
a `.env` file in the project root (gitignored), or set it in your shell:

```
GROQ_API_KEY=...
```

To run an agent on Claude instead, set `provider: anthropic` and
`model: claude-opus-5-5` in its `agent.yaml`, then either:

- `ant auth login` (browser sign-in, no key to copy). On Windows, install `ant`
  from the Windows zips at https://github.com/anthropics/anthropic-cli/releases
  or with `go install github.com/anthropics/anthropic-cli/v2/cmd/ant@latest`.
- Or create a key at https://platform.claude.com/keys/api-keys and set
  `$env:ANTHROPIC_API_KEY = "..."` in your shell. Don't commit it.

## Run

```powershell
.\.venv\Scripts\python -m harness coder                 # can read, list and write (write asks first)
.\.venv\Scripts\python -m harness reader                # read-only
.\.venv\Scripts\python -m harness coder --workspace ..\some-project
```

Run the Plan -> Build -> Review workflow:

```powershell
mkdir ..\calc-demo
.\.venv\Scripts\python -m harness --workflow build --workspace ..\calc-demo --goal "a calculator with add and divide"
```

Options: `--workspace PATH` sets the only folder the agent may touch (default:
current folder). `--no-fallbacks` turns off server-side refusal fallbacks (Anthropic only).

## Test

```powershell
.\.venv\Scripts\python -m pytest
```

The tests use a fake model client, so they need no credentials and cost nothing.

## How it works

```
you ──► agent loop (harness/loop.py)
           │  model sees ONLY the agent's granted tools
           ▼
        Model asks for a tool
           │
           ▼
        Broker (harness/broker.py)
           1. grant check      - is this tool in the agent's profile?
           2. input check      - does the input match the JSON Schema?
           3. policy           - effect class -> allow / approval / deny
           4. approval         - write/external tools ask you "Allow? [y/N]", full path first
           5. run              - tool runs, errors returned as short text
           6. audit            - one line in .mini/audit.jsonl, secrets redacted
           │
           ▼
        result goes back to the model; repeat until done or max_turns
```

| File | Role |
|---|---|
| `harness/capabilities.py` | `Capability` (stable ID, schema, effect, handler) and the frozen `Registry` |
| `harness/tools.py` | Built-in tools `fs.list`, `fs.read`, `fs.write`, confined to the workspace |
| `harness/agents.py` | Loads `agent.yaml` + `system.md`, attaches skills, resolves the exact grants |
| `harness/broker.py` | Policy, approval, audit, redaction - the single checkpoint |
| `harness/loop.py` | The agent loop (model -> tools -> model) with a turn limit |
| `harness/providers.py` | Picks the model provider; translates the loop's messages to and from Groq |
| `harness/workflow.py` | Runs agents stage by stage and decides whether each stage passed |
| `harness/__main__.py` | The CLI |

### Effect classes

| Effect | Default |
|---|---|
| `pure`, `read` | allow |
| `write`, `external` | ask you |
| `destructive` | deny |

Answering anything but `y` ends the turn: nothing else runs and you get the
prompt back, so the model can't keep asking.

### Blocked files

File tools refuse these in every workspace, for reading and writing, even if you approve:

- `.env` and `.env.*` (except `.env.example`, `.env.sample` and `.env.template`)
- the harness's own `harness/` and `.mini/` folders

### Agents and skills

An agent lives in `.mini/agents/<id>/`:

```yaml
# agent.yaml
id: coder
provider: groq        # or anthropic
model: qwen/qwen3.8-27b
capabilities:
  allow: ["fs.*"]     # wildcards allowed; exact names must exist
  deny: []
skills: [python-style]
limits:
  max_turns: 20
```

plus `system.md` with its role prompt.

A skill lives in `.mini/skills/<id>/SKILL.md`. Its instructions are appended
to the agent's prompt. Its `requires:` list must be a subset of the agent's
grants, or the agent refuses to start: **a skill can never add power.**

### Workflows

A workflow is a fixed list of stages in `.mini/workflows/<id>.yaml`. An agent does the
work in each stage; code checks a gate before the next one starts.

```
plan --gate--> build --gate--> review --gate--> done
                 ^               |
                 +-- problems ---+   (stops after 3 failed reviews)
```

| Stage | Agent | Gate |
|---|---|---|
| plan | `coder` | `plan.md` was written in this stage, is not empty, and you approve it |
| build | `coder` | at least one file was written |
| review | `reviewer` (read-only) | score is 8 or more and no high-severity problem |

- Gates use tool results, not the model's claims about what it did.
- Each stage starts a fresh conversation. It sees only what its prompt names, such as `{plan}`.
- A review stage refuses to load if its agent has any tool that can change things.
- File writes still ask you first. Declining one stops the workflow.
- The build gate does not run the code, and the score is the reviewer model's opinion.
- A run is not saved: if it stops, it starts again from the plan. Files already written stay.

### Add a tool

Register a `Capability` in `harness/tools.py`:

```python
registry.register(Capability(
    "web.fetch", "Fetch a URL.", {...json schema...}, "external", my_handler))
```

Then grant it to an agent in its `agent.yaml`. Because it is `external`, the
broker asks you before every call.

## Next steps

1. Save and resume sessions (`.mini/sessions/`)
2. A policy rules file with per-agent allow/deny rules (deny wins)
3. A `run_tests` tool limited to an allowlist of commands
4. MCP servers wrapped as `mcp://<server>/tools/<name>` capabilities
5. An append-only event log for crash-safe workflow runs
