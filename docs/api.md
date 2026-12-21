# Python API

Start with the [quickstart](../README.md) or the [integration guide](agents.md).
The examples below use the current checkout. For features missing from your
installed version, run `python -m pip install ./packages/mem-alive` from the
repository root.

## Scopes, keys and search

Share one `Memory` client across requests. After authorizing access, call
`memory.scope(namespace)` to get a `ScopedMemory` view. The view keeps the
namespace fixed across calls, including concurrent requests. It shares the
client's backend, providers and extractors. The caller closes those resources
after all requests finish. A scope prevents accidental mix-ups. Your host
still controls access.

```python
from mem_alive import Memory

async def lesson(memory: Memory, student_id: str):
    student = memory.scope(f"student:{student_id}")
    await student.remember("semantic", "Prefers diagrams", key="format")
    event_id = await student.remember("episodic", "Practiced adding fractions")
    preference = await student.get_by_key("semantic", "format")
    history = await student.recall("fractions", memory_type="episodic")
    return preference, history, event_id
```

| Operation on a scoped view | Result |
| --- | --- |
| `remember(memory_type, content, *, key=None, metadata=None, occurred_at=None)` | ID for a new observation or a replacement in the same slot |
| `get_by_key(memory_type, key)` | Active record or `None`, using exact identity without a model call |
| `recall(query, *, metadata=None, top_k=5, memory_type=None, threshold=0.3, relevance_filter=None)` | Ranked list of hits, possibly empty |
| `get(memory_id)` | Stored snapshot or `None` |
| `forget(memory_id)` | Removes one active record |
| `record_outcome(key, procedure, *, attempt_id, success)` | Procedure with observed results, or `None` before the first success |

The explicit namespace API below remains available, including
`memory.get_by_key(namespace, memory_type, key)`. Whole-scope erasure stays
on the parent client.

Use a key for a known setting or repeat delivery of the same event. Omit it
for independent observations. For free-form conversation, `AgentMemory.add`
extracts facts without keys and can supersede a matching inferred observation
when the user explicitly replaces one value. The prior record stays inspectable.
See the [conversation guide](integrations.md) for supported phrasing and
model requirements.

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
    event = Source(result, "application/json", uri="orders://delivery/42")
    return await memory.remember("episodic", "shop", event, key="delivery-42")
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
reranks it and applies one global limit. RAM and SQLite scan exactly. For
larger vector collections, install `mem-alive[lancedb]` and use the optional
[LanceDB backend](indexed.md).

## Procedure outcomes

Use `remember("procedural", ...)` for a rule you supply. To track how often
a procedure actually worked, pass observed results to `record_outcome`
with an independent attempt ID for each execution. Available in RAM and SQLite.

```python
from mem_alive import Memory

async def after_delivery(memory: Memory, run_id: str, passed: bool):
    await memory.record_outcome(
        "shop", "glass-v1", "Wrap glass in two layers of padding before shipping.",
        attempt_id=run_id, success=passed,
    )
    hits = await memory.recall(
        "shop", "glass", {"status": "established"}, memory_type="procedural"
    )
    return [hit for hit in hits if hit.outcome and hit.outcome.status == "established"]
```

The first success creates a candidate. A second distinct success establishes
it. Unfiltered recall includes candidates. Failures before the first success
return `None`. Later failures remain visible in `metadata["attempts"]` without
erasing prior evidence. For tracked procedures, `hit.outcome` exposes
`status`, `attempts` and `successes` without individual attempt IDs. It is
`None` for ordinary writes, even when they carry similarly named metadata.
Imported records with inconsistent counts or status return no outcome
summary. Recording another attempt against malformed evidence raises
`ValueError`. The host verifies results and checks applicability.
Reusing a recorded attempt ID with a different outcome raises `ValueError`. Use a
new key for changed steps. The returned record ID works with `get` and `forget`.
SQLite rejects a concurrent change with `ConcurrentWriteError`. Recheck the
scope and the observation before retrying.

## Recall and lifecycle

- Use a host-controlled namespace for each isolation boundary. Whitespace
  is significant. The host must authorize access to each namespace.
- `remember` returns the record ID. Unkeyed writes append. The same `key`
  replaces the whole record in one namespace and kind, including metadata.
  Supply a timezone-aware `occurred_at` for a past event.
- `recall(namespace, search_query, metadata=None, top_k=5, memory_type=None, *, threshold=0.3, relevance_filter=None)`
  returns scored hits with content, type, ID, namespace, timestamp,
  metadata, source and media type. Metadata filters require exact JSON
  values for every requested key. A zero budget returns an empty list.
- Without embeddings, matching uses word overlap. With embeddings, the score
  is cosine similarity. Set a threshold appropriate to your data and model.
- An optional async `relevance_filter(query, texts)` receives at most `top_k`
  shortlisted texts and returns one boolean per text. See the
  [filtering example](retrieval.md)
  before sending memory content to a model.
- `get(namespace, memory_id)` reads the stored snapshot. `forget(namespace, memory_id)`
  removes active data. SQLite keeps an audit history, including deleted text.
- `purge_namespace(namespace)` permanently removes the entire scope from
  RAM or SQLite, including history and conversation context. Authorize it in
  the host. A namespace digest and counter remain. See
  [retention limits](erasure.md).

Back up older SQLite databases before opening them. Opening a version 1 or
2 database upgrades its index to schema version 3. Older clients cannot
open the upgraded database.
