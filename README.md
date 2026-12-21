# mem-alive

Give a Python agent one place to recall facts, past events and procedures.
The async client runs offline with the standard library. Add SQLite for
persistence, an embedding model for paraphrases, or a custom backend for your own index.

## Try it from this branch

Python 3.11 or later is required. From the repository root, run
`python -m pip install ./packages/mem-alive`. The code below runs without a server or API key.

```python
import asyncio
from mem_alive import Memory, SQLiteBackend

async def main():
    async with SQLiteBackend("travel.sqlite3") as db:
        memory = Memory(db=db)
        await memory.remember("semantic", "lee", "Lee prefers a window seat.", key="seat")
        await memory.remember("episodic", "lee", "Seat 14A had a blocked window.", key="flight-8")
        await memory.remember("procedural", "lee", "Check the seat map before paying.", key="booking")

        for hit in await memory.recall("lee", "window seat", top_k=2):
            print(hit.memory_type, hit.content)

asyncio.run(main())
```

```text
semantic Lee prefers a window seat.
episodic Seat 14A had a blocked window.
```

Use `Memory()` for a process-local index. A write returns its ID. Omit `key` to
append a distinct observation, or reuse one within a namespace and memory type
to replace a value. Similarity never determines which fact to overwrite.
`get(namespace, id)` reads a snapshot and `forget(namespace, id)` removes it from recall.

## Choose an integration

| Need | Use |
| --- | --- |
| Text, UTF-8 files, JSON or tool output | [Source and file examples](packages/mem-alive/README.md#sources) |
| PDFs, images, audio, video or host-specific objects | [Async media extractors](packages/mem-alive/README.md#sources) |
| Vector retrieval or a custom store | [Embedding and storage contracts](packages/mem-alive/README.md#providers) |
| Automatic facts from chat, MCP tools or HTTP | [Conversation integrations](docs/integrations.md) |
| Upgrade from the three-store client | [Behavior changes and migration](docs/portable-memory.md) |

Callers control when to save and search. Choose the namespace in trusted host
code, keep different users separate and treat retrieved content as untrusted
data. SQLite retains change history after deletion. Both bundled stores use
exact scans suited to local collections.

## Development

```sh
uv run --locked --package mem-alive --all-extras --group dev pytest -q
uv run --locked --package mem-alive --all-extras --group dev ruff check .
uv run --locked --package mem-alive --all-extras --group dev ty check
uv run --locked --package mem-alive --all-extras --group dev python -m evals.core --strict
uv run --locked --package mem-alive --all-extras --group dev python -m evals.portable
uv build --package mem-alive --no-sources
python evals/release_workflow.py
```

See the [eval guide](evals/README.md) for live models and integration checks.
[Publishing](docs/releasing.md) is a separate manual step after review.
