# Conversation memory, MCP and HTTP

Use `AgentMemory` when a host provides conversation turns and wants model-driven
fact extraction, recent context, entity links and a rolling summary. For direct
control over all three memory types, use [Memory](../README.md).

Use a key when the host knows which value it is replacing, such as a
customer's preferred seat. Omit the key for independent events. For free-form
conversations, let the extractor propose observations without generating keys.
The [local trials](portable-memory.md#verification-on-2026-12-21) cover two
explicit changes. Other phrasings and models can produce different results.

## Run as an MCP server

Install Python 3.11 or newer and Ollama, then prepare both local models:

```sh
ollama pull qwen3:4b
ollama pull embeddinggemma
pip install 'mem-alive[mcp]'
mem-alive-mcp --db /absolute/path/memory.sqlite3 --namespace my-project
```

For a local checkout use `pip install './packages/mem-alive[mcp]'`.
The default inference model changed from `qwen3:8b` to `qwen3:4b`, the stock
model used in the live checks. To keep using an installed 8B model, pass
`--model qwen3:8b` or `model="qwen3:8b"` to `build_memory`. The database's
parent directory must already exist. Use the same embedding model
for the lifetime of a database. SQLite checks dimensions and the model name
supplied by the runtime. Model weights and Ollama are separate from the Python package.

An MCP client that supports stdio can use this configuration.

```json
{
  "mcpServers": {
    "memory": {
      "command": "mem-alive-mcp",
      "args": [
        "--db", "/absolute/path/memory.sqlite3",
        "--namespace", "my-project"
      ]
    }
  }
}
```

The server exposes `add_memory`, `search_memories`, `get_memory`, `list_memories`,
`update_memory`, `delete_memory` and `memory_history`. It fixes the namespace
at startup. Give the agent explicit instructions about when to save and
retrieve context. The server only sees calls the host makes.

## Python

Install the `agent` extra for conversation extraction. The `api` and `mcp` extras include it.

```python
import asyncio
from mem_alive.runtime import build_memory

async def main():
    async with build_memory("memory.sqlite3") as memory:
        await memory.add(
            [{"role": "user", "content": "This repository uses pytest."}],
            namespace="my-project",
            metadata={"user_id": "alice", "agent_id": "coding-agent"},
        )
        hits = await memory.search("How do I test this repository?", "my-project")
        print(hits)

asyncio.run(main())
```

`AgentMemory` accepts injected `EmbeddingProvider`, `InferenceProvider`, and
`SQLiteBackend` instances. `JSONInferenceProvider` supports Ollama and
OpenAI-compatible chat APIs with models that support JSON schema output.
This lets a framework call memory at its own turn boundaries without a framework
dependency. MCP and HTTP are adapters over this same service.

## How memory works

Use an exact, nonblank namespace per user or private conversation. Leading
and trailing spaces are significant. Older versions of `AgentMemory` trimmed
them, so use the previously stored spelling when opening an existing scope.
Metadata filters narrow search within a namespace. The rolling summary and
last ten messages are shared across that entire namespace.

Ingestion gives the model background first, then the new messages. The model
extracts facts, named entities and a summary. A repeat with identical text and
metadata returns `NONE` and the existing ID. Metadata equality uses JSON values,
so changing a tag or timestamp creates a distinct observation. `infer=False`
stores raw turns with embeddings and skips all language-model calls.

### What a correction does

Consider these three turns in a single namespace with the same metadata.

1. “We live in Rome.”
2. “We work in Rome.”
3. “We now live in Lima instead of Rome.”

If extraction agrees, the service stores “We live in Lima.” and marks the
first observation as superseded. Search still returns the work location.
`get`, `list` and `history` preserve the prior observation for inspection.
A subsequent “We live in Lima.” reuses the active ID.

This changes the earlier additive behavior for a narrow set of English
corrections. A single user turn must yield one fact and explicitly say
“X instead of Y” or “X rather than Y”. Values can be single words or
double-quoted phrases. The whole statement must match one prior inferred
fact among the ten recent and ten most relevant candidates, with identical
metadata. Ambiguity or unsupported phrasing leaves existing records active.
Similarity alone cannot retire a record. Raw captures, direct writes, manual
updates and legacy records without inference provenance stay under host
control. Use `update` or `delete` for explicit changes by ID.

Memories, entity links, context and history commit together after validation.
Captures serialize within a namespace on one client. A concurrent change
from another client rejects the stale transaction. Retry with fresh context.
Retrieval reranks the best `max(4 * limit, 60)` active vector matches using
lemmatized BM25 and entity specificity. Results include score components.

## HTTP and other integrations

Install `mem-alive[api]`, construct a service, and pass it to
`mem_alive.api.create_app(memory, namespace="my-project")`. Run that ASGI app with
your preferred server. The adapter owns the service lifetime and provides
`POST /memories`, `POST /memories/search`, scoped CRUD, and revision history.
Bind to loopback or add authentication in the host. Missing records return
404. Conflicting writes return 409, invalid input 422, provider failures 502
and storage outages 503.

## Data and operational limits

SQLite stores memories and entities in separate tables. Exact cosine search
scans the selected namespace. English lemmatization runs locally, with token
matching for other languages. Models receive conversation data, so choose
an endpoint suitable for the data you store.

Delete removes active memories and their entity links. History, summaries and
recent messages can retain previous content. Protect the database and its WAL
files accordingly.
