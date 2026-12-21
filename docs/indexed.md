# Indexed vector retrieval

Start with SQLite for exact recall over small local collections. Choose the
optional LanceDB backend for a larger vector collection where a bounded
shortlist and approximate nearest neighbors are acceptable. The portable
client imports its native dependencies only when you open this backend.

Install from the repository with
`python -m pip install './packages/mem-alive[lancedb,ollama]'`. Start Ollama
and run `ollama pull embeddinggemma`. The model's default dimension is 768.

```python
import asyncio
from mem_alive import LanceDBBackend, LocalEmbeddingProvider, Memory

async def main():
    async with (
        LocalEmbeddingProvider() as vectors,
        LanceDBBackend("travel.lance", dimension=768) as db,
    ):
        memory = Memory(vectors, db)
        await memory.remember("semantic", "lee", "Lee prefers window seats.", key="seat")
        hits = await memory.recall("lee", "window seats")
        print([hit.content for hit in hits])

asyncio.run(main())
```

Use a dedicated local directory per model and embedding dimension. Use one
writer per directory. Before indexing, LanceDB can search the stored vectors
directly. After loading a collection, call `await db.create_index()` inside
the context to build or refresh its IVF Flat cosine index. For bulk imports,
`await db.upsert_many(records)` accepts a list of pre-embedded `Record`
snapshots with distinct namespace and ID pairs.

The backend filters namespace, type, active state and requested JSON metadata
before shortlisting up to `max(32, 4 * top_k)` records. The index uses normalized
float32 vectors. The client reranks original vectors. Close scores, ties and
approximate search can change which records reach the shortlist.

LanceDB stores versions. Forgetting removes active records from recall.
Use SQLite for conversation extraction, procedure outcomes or namespace
erasure. These operations depend on stronger transaction or retention controls.

## Local measurement

Run `python -m evals.indexed --size 3000 --dimension 768` in the development
environment. The same deterministic vectors, queries and filters run on both
stores. The measurement excludes setup and real model calls. On 2026-12-21,
using Python 3.14.11 and LanceDB 0.37.1, the median of five warm queries was
596 ms with SQLite and 9 ms with LanceDB. Both returned six of six exact
self-matches first and passed the metadata check. This synthetic workload
measures local retrieval cost. It cannot predict paraphrase quality,
production latency or recall on a different collection.
