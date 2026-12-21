# Conversation memory, MCP and HTTP

Use `AgentMemory` when a host provides conversation turns and wants model-driven
fact extraction, recent context, entity links and a rolling summary. For direct
control over all three memory types, use [Memory](../README.md).

In [local trials](portable-memory.md#verification-on-2026-12-21), small models
sometimes missed new facts or paraphrased existing ones. Use direct writes
for records that must be retained exactly.

## Run as an MCP server

Install Python 3.11 or newer and Ollama, then prepare both local models:

```sh
ollama pull qwen3:8b
ollama pull embeddinggemma
pip install 'mem-alive[mcp]'
mem-alive-mcp --db /absolute/path/memory.sqlite3 --namespace my-project
```

For a local checkout use `pip install './packages/mem-alive[mcp]'`.
The database's parent directory must already exist. Use the same embedding model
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

Ingestion loads the scoped summary, the last ten messages, recent memories, and
memories related to the new turn. A model extracts facts, named entities, and an
updated summary. Exact text is deduplicated by SHA-256. Memories, entity links,
context, and audit changes commit in one transaction. Failures leave no partial
capture. `infer=False` stores raw message text without model inference or entity
extraction. It still requires embeddings.

New facts accumulate alongside older ones. Use `update` or `delete` when replacing information explicitly.
Updates regenerate embeddings, hashes, keyword tokens, and entity links.

Retrieval takes `max(4*K,60)` semantic candidates, then reranks those candidates
using lemmatized BM25 and entity specificity. Keyword or entity matches cannot
introduce additional memories. Results include scoring components. Namespace is
the isolation boundary. Metadata narrows the candidate set within it.

## HTTP and other integrations

Install `mem-alive[api]`, construct a service, and pass it to
`mem_alive.api.create_app(memory, namespace="my-project")`. Run that ASGI app with
your preferred server. The adapter owns the service lifetime and provides
`POST /memories`, `POST /memories/search`, scoped CRUD, and revision history.
Bind to loopback or add authentication in the host. Use a separate namespace
for each private conversation context. Summaries and recent messages are
shared by all callers of that namespace, even when search uses metadata filters.

## Data and operational limits

SQLite stores memories and entities in separate tables. Exact cosine search
scans the selected namespace. English lemmatization runs locally, with token
matching for other languages. Models receive conversation data, so choose
an endpoint suitable for the data you store.

Delete removes active memories and their entity links. History, summaries and
recent messages can retain previous content. Protect the database and its WAL
files accordingly.
