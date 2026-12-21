# Portable memory and migration

Use [Memory](../packages/mem-alive/README.md) when your application chooses
what to remember. Use the [conversation integration](integrations.md) for
turn extraction, summaries, entities and the existing MCP and HTTP tools.

## What changed

The original client embedded the query once per store and applied each store's
limit independently. With three stores a limit of one could return three hits.
It also used similarity to overwrite semantic memories. Two compatible facts
about PostgreSQL could erase one another.

The new path extracts the input once, embeds it once if configured, and asks
the backend for a scoped candidate set. One ranking pass enforces a single
budget. The core rechecks namespace, type, metadata and superseded status even
when an external index returns a broader pool. An index that filters after
truncating can still miss valid hits. Apply `Query.matches` before pruning.

| Earlier behavior | Migration |
| --- | --- |
| Required database and model | Keep `Memory(provider, db)` or use `Memory()` for offline lexical matching. |
| Three store classes | Use `remember(memory_type, namespace, fact, metadata)` and `recall(namespace, search_query, memory_type=...)`. The internal store modules were removed. |
| Implicit semantic replacement | Give successive values the same key, such as `key="primary-db"`. Preserve independent observations by omitting it. |
| Per-store budget, optional `None` | Omit the argument for five results or pass a nonnegative integer. Zero skips the search. |
| Raw records from recall | Read `Hit.content`, `Hit.score`, `Hit.source` and `Hit.media_type`. Use `get` for a stored snapshot. |
| Backend-specific vector search | Implement `candidates(query)` alongside scoped get, upsert and delete. Existing raw `search` calls remain available on both bundled backends. |
| Eager provider dependencies | Install `mem-alive[ollama]` for the HTTP embedder or `mem-alive[agent]` for conversation extraction. The MCP and API extras include the conversation dependencies. |

## Ownership and failure behavior

The host owns namespaces, identity, original media, stream consumption,
provider clients and database lifetime. Use a separate namespace for each
isolation boundary. Metadata is for filtering, and plays no part in a keyed
write's identity. A key maps to one ID per namespace and type. Last committed
write wins. Replays can refresh timestamps and add SQLite history even when
the number of active records stays the same. Preserve the original event time
with `occurred_at` when replaying an episode.

A procedure is a rule the host chose to store. The client does not certify that
the steps worked. Unkeyed corrections coexist until the host explicitly
removes or replaces a record. Unsupported media, invalid embeddings and failed
extractors propagate before the write. SQLite commits one record atomically.
Cancellation during a worker-thread commit can arrive after the write succeeds.

The SQLite schema stays at version 2. Records without source fields read as
plain text. Use the original provider for an existing vector database. Pass
`embedding_model` to SQLite to bind a model identity, since dimensions alone
cannot identify a model. Lexical databases reserve dimension zero. Changing
the embedding space requires reindexing in a separate database. Do not write
a new-format database with an older client. Deletion removes active records
but retains SQLite audit payloads. Store only information you can retain.

## Ranking

Offline search uses Unicode word tokens, case folding and a small English
stop list. The score averages query coverage and binary term cosine, so an
exact word in a long document can qualify. This is a lexical baseline.
Vector search uses cosine similarity. Scores must be positive and reach
`threshold` (default 0.3). On ties, procedures get credit for matching query
terms, then newer observations precede older ones. The ID breaks remaining
ties. Calibrate thresholds against each model and domain before relying on
abstention. Both local adapters scan eligible records, with no approximate
index or inference-time reranker.

## Verification on 2026-12-21

| Behavior | Evidence |
| --- | --- |
| Global ranking, isolation, retention and keyed replacement | `evals.core --strict` passed 7/7 with fixed vectors. The previous baseline was 5/7. The version scenario now explicitly keys the two writes. |
| Offline media, file input, filters, replay, deletion and restart | `evals.portable` passed 11/11 in SQLite, including a fixture captioner. |
| Live paraphrases and abstention | `evals.portable --live` passed 9/9 with local Ollama `embeddinggemma:latest` (85462619ee72), threshold 0.3 and top-1 queries for all three types. |
| Conversation integration | The scripted lifecycle passed 7/7. SQLite passed 9/9, hybrid ranking 5/5 and MCP/HTTP 9/9. |
| Optional live conversation extraction | Variable. The final three `qwen3:4b-16k` trials passed 3/7, 3/7 and 7/7 checks. Both `qwen3:14b-16k` trials passed 5/7. |
| Upgrade | Opened a SQLite database written by upstream commit `c3e9bc1`, recalled an existing vector record, read its history and added a new observation. |
| Distribution | The [release dry run](../evals/release_workflow.py) built both archives and ran the offline eval from an isolated wheel. |

Ollama rejected the original large summary grammar and once produced a
misaligned entity response. Summary length is now checked in Python. Entity
requests specify one group per input, with response validation retained.
Ollama structured generation requests set `think=false`.

To reproduce the separate conversation check, run
`uv run --package mem-alive --extra agent python -m evals.agent_memory --live --model qwen3:4b-16k`
or select `qwen3:14b-16k`. Both used Ollama 0.30.11, model IDs 839107ed7441 and
d19004a0061d respectively, `embeddinggemma`, temperature 0 and threshold 0.3.
The smaller model sometimes repeated a fact from context and missed the next
observation. The larger one restated existing facts differently. Exact-text
deduplication then admitted extra records. A wrong record count also fails
the restart check, even if every record survives on disk. Automatic extraction
remains model-dependent. Use direct keyed writes when the host knows the facts.

Run the [development commands](../README.md#development) and [eval commands](../evals/README.md)
to reproduce these checks. The travel example is a small end-to-end probe.
The held-out retrieval corpus, advanced evidence and procedure contracts,
and paired coding-agent study remain separate.
