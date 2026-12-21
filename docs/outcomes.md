# Does prior context change a local agent's workflow?

Use this paired experiment to check how an agent applies remembered
preferences and evidence. Each call chooses from a fixed menu of workflows.
The host runs only local, predefined operations. Results measure workflow
selection on miniature tasks. They cannot establish open-ended code quality
or token savings on a real repository.

Run from the repository root with Ollama and `qwen3:4b` installed.

```sh
uv run --locked --package mem-alive --group dev python -m evals.coding_agent > runs.json
python -m evals.coding runs.json
```

The adapter prints progress to stderr and JSON to stdout. Exit 1 means
at least one pair failed. An HTTP failure exits 2. Keep the JSON even
when a task fails. Pass `--trials 4` to rotate menu order between trials
and `--no-think` to disable model thinking. The same task, menu, model,
settings, seed and starting state apply to both arms of each pair.

## What the experiment tests

The host translates [session A events](../evals/coding_cases.json) using
the supplied event types and fixture-specific phrase matches for scope,
decision keys and tool outcomes. The task family determines the lookup
topic. Agent claims alone are ignored. The
[coding product](../packages/mem-alive-coding/README.md) uses the portable
client to store observations and independent outcomes in SQLite. After
reopening, the host looks up a known topic for test order, formatting or
cache choices. A repository decision takes precedence over a user default.
Other tasks search repository content for one match. The paired trials use
the Python interface. The [stdio eval](../evals/coding_mcp.py) exercises
the MCP tools with separate processes.

Each arm receives a fresh chat with the original session B task. Only
the memory-on arm can receive the recalled text and status. For procedures
it also receives the total attempt and verified success counts. The scorer's
IDs, expected answers and oracles stay outside the prompt. The host never
asks the user to repeat an instruction.

The [fixtures](../evals/coding_tools.py) check SQLite callback delivery
and test order, a formatted parser grammar at review time, a cache
round trip, a non-null migration with existing data, queue recovery and
HTTP retries against a mock transport. Queue policies run against both a
stalled and a healthy worker. The report records the chosen workflow,
evidence, Ollama's prompt evaluation count and context per task. Retrieval
timing includes opening SQLite and is measured once per case.

## Coding product on 2026-12-21

One fresh trial with Ollama 0.30.11 and `qwen3:4b` (359d7dd4bcda),
temperature 0, seed 1 and thinking enabled completed all 16 calls.
All eight memory-on tasks passed their artifact checks, compared with
four memory-off tasks. All eight received exactly the expected context,
including the empty result, with zero restatements or regressions.
This trial tests a fixed task menu and explicit host mapping. It does
not measure automatic capture or general performance in a coding agent.

## Earlier development trials on 2026-12-21

The experiment uses Ollama 0.30.11, qwen3:4b (359d7dd4bcda) and
temperature 0. Allow several minutes for all 16 calls with thinking enabled.

The first host implementation converted a successful recovery check into
an instruction to restart the worker. With the status and evidence counts
included, the model succeeded on 7/8 tasks with memory and 3/8 without.
All eight cases received the expected context. On the candidate procedure
the model skipped inspection and restarted even a healthy worker in the
simulation. The scorer correctly failed that pair.

The host now records what the tool observed, preserving the difference
between evidence and an instruction. For consequential operations, check
preconditions and enforce required approval in the host. A retrieved
procedure alone cannot authorize an action.

With thinking enabled, both procedure pairs passed when rerun with the
observed result. Combining those new calls with the six unchanged pairs
from the first run yielded 8/8 with memory and 3/8 without it. The six
reused pairs had identical prompts and conditions. This is a development
result on the same fixtures that motivated the change.

Four fresh trials with `--no-think --trials 4` rotated the choices by one
position each time. Menus of size three repeat their first order on trial
four. All 32 pairs received exactly the expected context, including empty
context for the retry case. The model completed 19/32 tasks with memory
and 15/32 without it. Eight outcomes improved and four regressed. The
regressions involved callback test order, formatting order and two
migration attempts. The scorer exited 1. Total model-reported prompt
tokens rose from 3,272 to 4,100. Evaluate the full agent on your own
workflows before depending on the model to apply remembered evidence.
