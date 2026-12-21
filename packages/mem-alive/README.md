# mem-alive

Async memory for Python agents. Store facts, past events and procedures in
one namespace and retrieve the best matches with one `recall()` call.

Install with `python -m pip install mem-alive` on Python 3.11 or newer.
The base package has no third-party runtime dependencies.

```python
import asyncio
from mem_alive import Memory

async def main():
    memory = Memory()
    await memory.remember("semantic", "shop", "Billing uses PostgreSQL.", key="billing-db")
    await memory.remember("episodic", "shop", "Billing timed out during migration.")
    await memory.remember("procedural", "shop", "Back up billing before migration.")

    hits = await memory.recall("shop", "billing migration", top_k=2)
    for hit in hits:
        print(hit.memory_type, hit.content, hit.score)

asyncio.run(main())
```

Use `async with SQLiteBackend("memory.sqlite3") as db:` and `Memory(db=db)`
for persistence. The host owns any database and provider it injects into `Memory`.

Use a key for a known setting or repeat delivery of the same event. Omit it
for independent observations. For free-form conversation, `AgentMemory.add`
extracts facts without keys and can supersede a matching inferred observation
when the user explicitly replaces one value. The prior record stays inspectable.
See the [conversation guide](https://github.com/Indira-kumar/mem-alive/blob/main/docs/integrations.md)
for supported phrasing and model requirements.

## Sources

Supply a string or a `Source` to either `remember` or `recall`. A source carries
a payload, a bare media type and an optional URI. Built-in extractors accept
UTF-8 text and JSON, including structured objects and encoded JSON. A URI is
a label. The client never follows it.

```python
from mem_alive import Memory, Source

async def capture(memory: Memory, path: str, result: dict):
    notes = await Source.from_file(path, media_type="text/markdown")
    await memory.remember("semantic", "shop", notes)
    event = Source(result, "application/json", uri="tool://deploy/42")
    return await memory.remember("episodic", "shop", event, key="deploy-42")
```

Connect any other medium with an async function that returns searchable text.
The host can supply a captioner, speech recognizer, document parser or an
adapter for its own objects. The same extractor works on queries.

```python
from mem_alive import Memory, Source

def voice_memory(speech_client) -> Memory:
    async def transcript(source: Source) -> str:
        return await speech_client.transcribe(source.data)

    return Memory(extractors={"audio/wav": transcript})

async def capture_call(speech_client, audio: bytes):
    memory = voice_memory(speech_client)
    call = Source(audio, "audio/wav", uri="calls://support/42")
    await memory.remember("episodic", "support", call)
    return await memory.recall("support", "refund")
```

Only extracted text, source reference, media type and record fields are
persisted. Keep the originals in your own system. Unhandled formats and
failed extractors raise before the write. Feed large inputs one chunk at a
time, with a separate key and source locator for each chunk.
`Source.from_file` reads the whole file.

## Providers

For semantic similarity, install `mem-alive[ollama]`, run Ollama locally and
pull `embeddinggemma`. Use a fresh database for a different model or for
switching between lexical and vector retrieval.

```python
from mem_alive import LocalEmbeddingProvider, Memory, SQLiteBackend

async def search():
    async with (
        LocalEmbeddingProvider(model="embeddinggemma") as embeddings,
        SQLiteBackend("vectors.sqlite3", embedding_model="embeddinggemma") as db,
    ):
        memory = Memory(embeddings, db)
        await memory.remember("semantic", "lee", "I prefer a window seat.", key="seat")
        return await memory.recall("lee", "Where do I like to sit on a flight?")
```

Bring another model by implementing
`async embed(texts: list[str]) -> list[list[float]]`. Return one finite,
nonzero vector per text, in order and with a consistent dimension.
Neither protocol requires inheritance.

A `StorageBackend` implements four async methods with the public `Record`
and `Query` types.

| Method | Contract |
| --- | --- |
| `upsert(memory)` | Atomically store a snapshot by namespace and ID. |
| `get_memory_by_id(namespace, id)` | Return a detached record or `None`. |
| `delete(namespace, id)` | Remove the scoped record if present. |
| `candidates(query)` | Return a list of eligible snapshots. Filter with `query.matches(record)` before applying any candidate budget. |

An index can use `query.vector` and `query.text` to narrow the pool. The client
reranks it and applies one global limit. Both built-in stores scan exactly.
The `lancedb` extra installs the third-party client only. Supply your own
`StorageBackend` adapter to use it.

## Recall and lifecycle

- Use a host-controlled namespace for each isolation boundary. Whitespace
  is significant. The host must authorize access to each namespace.
- `remember` returns the record ID. Unkeyed writes append. The same `key`
  replaces the whole record in one namespace and kind, including metadata.
  Supply a timezone-aware `occurred_at` for a past event.
- `recall(namespace, search_query, metadata=None, top_k=5, memory_type=None, *, threshold=0.3)`
  returns scored hits with content, type, ID, namespace, timestamp,
  metadata, source and media type. Metadata filters require exact JSON
  values for every requested key. A zero budget returns an empty list.
- Without embeddings, matching uses word overlap. With embeddings, the score
  is cosine similarity. Set a threshold appropriate to your data and model.
- `get(namespace, memory_id)` reads the stored snapshot. `forget(namespace, memory_id)`
  removes active data. SQLite keeps an audit history, including deleted text.

Back up older SQLite databases before opening them. Opening a version 1 or
2 database upgrades its index to schema version 3. Older clients cannot
open the upgraded database.
