# mem-alive

Give a Python agent one place to recall facts, past events and procedures.
The async client runs offline with the standard library. Add SQLite for
persistence, an embedding model for paraphrases, or a custom backend for your own index.

## Install

Use Python 3.11 or later. The base install has no third-party dependencies.

```sh
python -m pip install mem-alive
```

The example below works with [PyPI 0.1.2](https://pypi.org/project/mem-alive/0.1.2/)
and this checkout. For **unreleased** features including relevance filtering,
procedure outcomes and namespace erasure, run
`python -m pip install ./packages/mem-alive` from the repository root.
The [LanceDB guide](docs/indexed.md) includes the optional install for vector indexing.

## Save and recall across sessions

Run this script twice. The three keys keep the database at three active
records, even across restarts. No model, server or API key is required.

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

Start with `Memory` when your application chooses what to save. The default search
matches words. Use embeddings for paraphrases. Choose `AgentMemory` for model-driven
conversation extraction, summaries and entity links. Its writes are semantic facts.

| Need | Use |
| --- | --- |
| Text, UTF-8 files, JSON or tool output | [Source and file examples](packages/mem-alive/README.md#sources) |
| PDFs, images, audio, video or host-specific objects | [Async media extractors](packages/mem-alive/README.md#sources) |
| Vector retrieval or a custom store | [Embedding and storage contracts](packages/mem-alive/README.md#providers) |
| Automatic facts from chat, MCP tools or HTTP | [Conversation integrations](docs/integrations.md) |
| Filter a shortlist for evidence that answers the question | [Retrieval guide and results](docs/retrieval.md) |
| Learn from verified tool runs | [Procedure outcomes](packages/mem-alive/README.md#procedure-outcomes) |
| Search larger vector collections | [LanceDB setup and benchmark](docs/indexed.md) |
| Remove a user's data including history and model context | [Namespace erasure](docs/erasure.md) |
| Upgrade from the three-store client | [Behavior changes and migration](docs/portable-memory.md) |

Callers control when to save and search. Choose the namespace in trusted host
code, keep different users separate and treat retrieved content as untrusted
data. SQLite retains change history after deletion. A namespace is the unit of
erasure. Keep users in distinct namespaces even when using metadata filters.

See [paired task results](docs/outcomes.md) for a small experiment measuring how
recalled context affects a local model's choice of workflow.

## Development

Run the same offline checks used on pull requests and before publication.

```sh
bash scripts/verify.sh
python evals/release_workflow.py
```

The second command tests an isolated wheel and checks the source distribution
without publishing. See the [eval guide](evals/README.md#repeat-live-evals)
for repeated live tests against local Ollama models.
[Publishing](docs/releasing.md) is a separate manual step after review.
