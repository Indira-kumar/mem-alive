# mem-alive

A lightweight memory layer for AI agents in Python.

If I tell my coding agent how to run tests in a repo, I shouldn't have to
tell it again in the next session.

## Three kinds of memory

- **Semantic** — This repo uses `uv`.
- **Episodic** — The last build failed on Python 3.11.
- **Procedural** — Run tests with `uv run pytest`.

## Install

```sh
pip install mem-alive
```

Requires Python 3.11+. The base package has no external dependencies.

## Usage

```python
import asyncio
from mem_alive import Memory, SQLiteBackend

async def main():
    async with SQLiteBackend("memory.sqlite3") as db:
        memory = Memory(db=db)
        await memory.remember(
            "procedural", "shop", "Run tests with uv run pytest.", key="tests"
        )

        for hit in await memory.recall("shop", "How do I run tests?", top_k=1):
            print(hit.content)

asyncio.run(main())
```

```text
Run tests with uv run pytest.
```

`shop` is the namespace for this repo. Reuse the same key to update the command.
SQLite keeps it across sessions. Use `Memory()` for in-memory storage.

## Give this prompt to your coding agent

```
Integrate mem-alive into this project. Follow the guide at
https://raw.githubusercontent.com/Indira-kumar/mem-alive/main/docs/agents.md

Keep the changes minimal. Add and run a test for recall across sessions.
```

[Agent guide](docs/agents.md) · [Python API](docs/api.md) · [MCP and HTTP](docs/integrations.md)

## Development

```sh
bash scripts/verify.sh
python evals/release_workflow.py
```

[Evals](evals/README.md) · [Migration](docs/portable-memory.md) · [Releases](docs/releasing.md)
