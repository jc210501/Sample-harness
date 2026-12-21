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

Credentials: the bundled agents run `prime-intellect/intellect-4` on OpenRouter. This is a
paid model, so every run charges your OpenRouter account. Put your key in a `.env` file in the
project root (gitignored), or set it in your shell:

```
OPENROUTER_API_KEY=...
```

When OpenRouter is busy, the harness waits and retries for about a minute before it gives up.
Its free models (ids ending in `:free`) share a pool that is often busy.

To run an agent on Groq instead, add `GROQ_API_KEY=...` to `.env` and set this in its
`agent.yaml`:

```yaml
provider: groq
model: qwen/qwen3.8-27b
```

These are also the defaults when an `agent.yaml` names no provider or model.

To run an agent on Claude instead, set `provider: anthropic` and
`model: claude-opus-5-5` in its `agent.yaml`, then either:

- `ant auth login` (browser sign-in, no key to copy). On Windows, install `ant`
  from the Windows zips at https://github.com/anthropics/anthropic-cli/releases
  or with `go install github.com/anthropics/anthropic-cli/v2/cmd/ant@latest`.
- Or create a key at https://platform.claude.com/keys/api-keys and set
  `$env:ANTHROPIC_API_KEY = "..."` in your shell. Don't commit it.

## Run

```powershell
.\.venv\Scripts\python -m harness coder                 # can read, list, write and run tests (the last two ask first)
.\.venv\Scripts\python -m harness reader                # read-only
.\.venv\Scripts\python -m harness coder --workspace ..\some-project
```

Run the Plan -> Build -> Test -> Review workflow:

```powershell
mkdir ..\calc-demo
.\.venv\Scripts\python -m harness --workflow build --workspace ..\calc-demo --goal "a calculator with add and divide"
```

Options: `--workspace PATH` sets the only folder the agent may touch (default:
current folder). `--no-fallbacks` turns off server-side refusal fallbacks (Anthropic only).

### Continue a chat

Chats are saved as you go. To pick up the latest one with the same agent in the same workspace:

```powershell
.\.venv\Scripts\python -m harness coder --workspace ..\some-project --resume
```

- Without `--resume` you start a new chat; the old one stays saved.
- A turn is saved when it completes. If one fails or you press Ctrl+C, that turn is not in the saved chat,
  but files it already wrote stay.
- Only the conversation is saved. Permissions, policy and the model come from the current config files, so
  you can change those between sittings.
- The files are in `.mini/sessions/` (gitignored), in plain text, **including the contents of files the agent read**.
  Delete a file to forget that chat.
- The whole conversation is sent to the model every time, so start a new chat when the topic changes.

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
           3. policy           - defaults + .mini/policy.yaml -> allow / approval / deny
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
| `harness/delegation.py` | Sub-agents: narrows a helper's permissions and runs it |
| `harness/mcp_tools.py` | Starts MCP servers and turns their tools into capabilities |
| `harness/testing.py` | The `tests.run` tool: runs pytest in the workspace with one fixed command |
| `harness/agents.py` | Loads `agent.yaml` + `system.md`, attaches skills, resolves the exact grants |
| `harness/policy.py` | Default decision per effect class, plus the rules in `.mini/policy.yaml` |
| `harness/broker.py` | Approval, audit, redaction - the single checkpoint |
| `harness/loop.py` | The agent loop (model -> tools -> model) with a turn limit |
| `harness/providers.py` | Picks the model provider; translates the loop's messages to and from Groq and OpenRouter |
| `harness/workflow.py` | Runs agents stage by stage and decides whether each stage passed |
| `harness/runs.py` | The append-only log behind saved workflow runs and chats |
| `harness/sessions.py` | Saves each chat turn and rebuilds the conversation on `--resume` |
| `harness/__main__.py` | The CLI |

### Effect classes

| Effect | Default |
|---|---|
| `pure`, `read` | allow |
| `write`, `external` | ask you |
| `destructive` | deny |

Answering anything but `y` ends the turn: nothing else runs and you get the
prompt back, so the model can't keep asking.

### Policy rules

`.mini/policy.yaml` adds limits per agent, tool and folder:

```yaml
- agents: [pm, architect]
  tools: [fs.write]
  outside: [docs]           # applies to every path except docs/; use inside: for the opposite
  decision: deny            # or ask
  reason: this role writes documents, and only in docs/
```

- **A rule can only make things stricter.** The strictest match wins: deny, then ask, then allow.
  There is no `allow`, so no rule can skip your approval or give an agent a tool it was not granted.
- A denied call is never put to you for approval. The agent gets the reason, so it can correct itself,
  and you see a line such as `[blocked] pm: fs.write notes.md - policy: ...`. Blocked files and tools the
  agent was not granted are shown the same way.
- A mistake in the file, such as an unknown agent or tool, stops the harness from starting.
- Rules cover the harness's tools, not code that `tests.run` executes.

The file ships with two rules: `pm` and `architect` write only in `docs/`, and nobody writes in `.git/`.

### Blocked files

File tools refuse these in every workspace, for reading and writing, even if you approve:

- `.env` and `.env.*` (except `.env.example`, `.env.sample` and `.env.template`)
- the harness's own `harness/` and `.mini/` folders

### Agents and skills

An agent lives in `.mini/agents/<id>/`:

```yaml
# agent.yaml
id: coder
provider: openrouter  # or groq, anthropic
model: prime-intellect/intellect-4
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
plan --gate--> build --gate--> test --gate--> review --gate--> done
                 ^               |               |
                 +-- failures ---+-- problems ---+   (stops after 3 failures of either)
```

| Stage | Agent | Gate |
|---|---|---|
| plan | `coder` | `plan.md` was written in this stage, is not empty, and you approve it |
| build | `coder` | at least one file was written |
| test | none - the engine runs pytest | at least one test passed and none failed |
| review | `reviewer` (read-only) | score is 8 or more and no high-severity problem |

- Gates use tool results, not the model's claims about what it did.
- Each stage starts a fresh conversation. It sees only what its prompt names, such as `{plan}`.
- A review stage refuses to load if its agent has any tool that can change things.
- File writes still ask you first. Declining one stops the workflow.
- The coder writes the tests too, so passing them proves only what they check. The reviewer is asked to
  judge the tests, and its score is a model's opinion.

#### Resume a stopped run

If a run stops (rate limit, Ctrl+C, a declined approval), use the same command with `--resume`
instead of `--goal`. Stages that passed are not run again; the one that stopped starts over.

```powershell
.\.venv\Scripts\python -m harness --workflow build --workspace ..\calc-demo --resume
```

- Each step is added to `.mini/runs/<time>.jsonl` (gitignored) as it happens. Resuming replays that file.
- It continues the latest run of that workflow in that workspace.
- You can change an agent first, for example its model. If the workflow file itself changed, start a new run.
- Later stages use the document text that passed, even if you edited the file since (you get a note).
- After 3 failed test runs or reviews, each resume allows one more fix and review.
- The log holds your goal and the documents in plain text.

### BMAD-style workflow

[BMAD](https://github.com/bmad-code-org/BMAD-METHOD) splits software work between agents that
play agile team roles, each handing a document to the next. `.mini/workflows/bmad.yaml` is a
small version of the idea, on the same engine. It is not the BMAD package itself.

```powershell
.\.venv\Scripts\python -m harness --workflow bmad --workspace ..\calc-demo --goal "a calculator with add and divide"
```

| Stage | Agent | Output | You approve it? |
|---|---|---|---|
| prd | `pm` | `docs/prd.md` - what to build, as numbered requirements | yes |
| architecture | `architect` | `docs/architecture.md` - files, functions, decisions | yes |
| stories | `pm` | `docs/stories.md` - small stories with acceptance criteria | no (only its file write) |
| **for each story:** | | | |
| build | `coder` | the code and tests for this story only | no (only its file writes) |
| test | none | pytest's result; failures go back to build | yes, each run |
| review | `reviewer` | score and problems; failures go back to build | no |

Each story must pass its tests and review before the next one starts. Every test run includes the
earlier stories' tests, so a story that breaks an earlier one is caught. `--resume` continues at the
story that stopped.

Two settings make the loop, and any workflow can use them:

```yaml
- id: stories
  must_write: docs/stories.md
  split: true             # cut the document at its "## S1 - title" headings (at most 10)
- id: build
  for_each: stories       # repeat for each story; {item} in the prompt is the current one
```

Neighbouring stages with the same `for_each` repeat together. Their outputs and failure counts start
clean for each story.

Left out: layered customization of a role.

### Running tests

`tests.run` runs pytest in the workspace and takes no input, so a model cannot choose the command.
It asks you every time, stops after 60 seconds, and does not pass your API keys to the tests.

**It is not a sandbox.** Test code written by a model runs as you: it can read and change any file you
can, and use the network. Read the files before you approve, or run the harness in a container.

### MCP servers

[MCP](https://modelcontextprotocol.io) lets an outside program offer tools. List it in `.mini/mcp.yaml`:

```yaml
servers:
  notes:
    command: [python, examples/notes_server.py, examples/notes.txt]
    tools:
      list_notes: read      # runs freely
      add_note: write       # asks you
```

Try it with the bundled server, which needs no account:

```powershell
.\.venv\Scripts\python -m harness notes
```

Each tool becomes a capability named `mcp://notes/tools/add_note`. It goes through the same grant, input,
policy, approval and audit steps as a built-in tool, and policy rules can name it (`tools: ["mcp://notes/*"]`).

- **You decide how risky a tool is, not the server.** Its own safety hints are ignored.
- **Tools you don't list don't exist** for agents, even if the server adds more later.
- A server starts only when an agent in the run was granted one of its tools, and stops at the end.
- It gets no API keys unless you name them under `env`.
- **A server is a program running as you.** The workspace limit, blocked files and `inside`/`outside` rules
  do not apply to what it does. Only add servers you trust.
- Text from a tool can contain instructions meant to trick the model. Keep `write` and `external` honest so
  you are asked before anything happens.
- Server error output goes to `.mini/mcp.log`. Only servers started by a command (stdio) are supported, not URLs.

### Sub-agents

An agent can hand a task to a helper and get its answer back. In `agent.yaml`:

```yaml
capabilities:
  allow: ["fs.*", "tests.run", "agent.delegate"]
delegates: [coder, reviewer]    # the only agents it may use
```

Try the bundled `lead`, which has `coder` write and `reviewer` check:

```powershell
.\.venv\Scripts\python -m harness lead --workspace ..\calc-demo
```

- **A helper gets only the tools that both it and its parent have.** Asking a stronger agent gains nothing.
- **The parent's policy rules still apply.** If `pm` may write only in `docs/`, so may any helper working for it.
- A helper sees only the task text, not the parent's conversation, and the parent sees only its answer.
- A helper cannot have helpers of its own.
- You approve a helper's risky actions as usual; the prompt says who is asking, such as
  `coder (for lead)`. Saying no ends the parent's turn too.
- Each action is logged under the helper's id, with `on_behalf_of` naming who asked.
- Helpers make their own model calls, up to their own turn limit per task, so this uses more quota.

The helper's `description` in its `agent.yaml` tells the parent what it is for.

### Add a tool

Register a `Capability` in `harness/tools.py`:

```python
registry.register(Capability(
    "web.fetch", "Fetch a URL.", {...json schema...}, "external", my_handler))
```

Then grant it to an agent in its `agent.yaml`. Because it is `external`, the
broker asks you before every call.
