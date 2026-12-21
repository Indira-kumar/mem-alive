# mem-alive

Store and recall facts, events, and procedures in Python applications.
Keep a customer's preferences up to date, revisit a student's past lessons,
or find the steps for handling a return.

The async API works in memory or with SQLite. The base package uses only
the Python standard library. Search by keyword offline, look up a known key
directly, or bring an embedding model for similarity search.

## Install

Requires Python 3.11+. For the scoped API shown here, install from this checkout.

```sh
python -m pip install ./packages/mem-alive
```

`python -m pip install mem-alive` installs the latest published release,
which may have a different API.

## Save and recall a preference

```python
import asyncio
from mem_alive import Memory, SQLiteBackend

async def main():
    async with SQLiteBackend("travel.sqlite3") as db:
        traveler = Memory(db=db).scope("traveler:42")
        await traveler.remember("semantic", "Prefers a window seat.", key="seat")

    async with SQLiteBackend("travel.sqlite3") as db:
        traveler = Memory(db=db).scope("traveler:42")
        for hit in await traveler.recall("seat", top_k=1):
            print(hit.content)

asyncio.run(main())
```

```text
Prefers a window seat.
```

Choose the scope in your application. Each scope has its own keys and search
results. To update the preference, write another value with the same type and
key. To read it directly, use `await traveler.get_by_key("semantic", "seat")`.
For temporary storage, keep a `Memory()` instance for the life of your application.

## Three kinds of memory

| Kind | What it records | Travel example |
| --- | --- | --- |
| Semantic | A fact or preference | Lee prefers a window seat. |
| Episodic | A particular event and its outcome | Lee missed the connection in Kyoto and took the next train. |
| Procedural | How to complete a task | To change a reservation, hold the new seat before releasing the old one. |

Omit the key to keep independent observations. Use `metadata` to filter
results, `Source` to link them to original material, and `forget` to remove
a record from active recall. [SQLite retains audit history](docs/erasure.md).

[Python API](docs/api.md) · [Integration guide](docs/agents.md) · [Conversation memory, MCP and HTTP](docs/integrations.md)

## Built with mem-alive

[Repository memory for coding assistants](packages/mem-alive-coding/README.md)
is a separate MCP server. It uses the same Python API to keep decisions and
investigations scoped to a user and repository. Its [implementation](packages/mem-alive-coding/src/mem_alive_coding)
shows how to add product-specific behavior without changing the storage or ranking code.

## Development

```sh
bash scripts/verify.sh
python evals/release_workflow.py
```

[Evals](evals/README.md) · [Migration](docs/portable-memory.md) · [Releases](docs/releasing.md)
