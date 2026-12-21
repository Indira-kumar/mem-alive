# Portable memory and migration

Use [Memory](api.md) when your application chooses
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
| Backend-specific vector search | Implement `candidates(query)` alongside scoped get, upsert and delete. Existing raw `search` calls remain available on RAM and SQLite. |
| Eager provider dependencies | Install `mem-alive[ollama]` for the HTTP embedder or `mem-alive[agent]` for conversation extraction. The MCP and API extras include the conversation dependencies. |

## Ownership and failure behavior

The host owns namespaces, identity, original media, stream consumption,
provider clients and database lifetime. Use a separate namespace for each
isolation boundary. Metadata is for filtering, and plays no part in a keyed
write's identity. A key maps to one ID per namespace and type. Last committed
write wins. Replays can refresh timestamps and add SQLite history even when
the number of active records stays the same. Preserve the original event time
with `occurred_at` when replaying an episode.

Use `remember` for rules supplied by the host. To track independently checked
results, see [procedure outcomes](api.md#procedure-outcomes).
Unkeyed corrections coexist until the host explicitly
removes or replaces a record. Unsupported media, invalid embeddings and failed
extractors propagate before the write. SQLite commits one record atomically.
Cancellation during a worker-thread commit can arrive after the write succeeds.

Back up existing databases before upgrading. The first open migrates SQLite
schema versions 1 and 2 to version 3 in a transaction. The unique index now
covers active conversation hashes and metadata, so a superseded statement
can be asserted again. Historical payloads stay intact. Old records without
inference provenance remain ineligible for automatic supersession.
Records without source fields read as plain text. Use the original provider for an existing vector database. Pass
`embedding_model` to SQLite to bind a model identity, since dimensions alone
cannot identify a model. Lexical databases reserve dimension zero. Changing
the embedding space requires reindexing in a separate database. Do not write
a new-format database with an older client. Deletion removes active records
but retains SQLite audit payloads. See [namespace erasure](erasure.md) to reset a complete scope.

## Ranking

Offline search uses Unicode word tokens, case folding and a small English
stop list. The score averages query coverage and binary term cosine, so an
exact word in a long document can qualify. This is a lexical baseline.
Vector search uses cosine similarity. Scores must be positive and reach
`threshold` (default 0.3). On ties, procedures get credit for matching query
terms, then newer observations precede older ones. The ID breaks remaining
ties. Calibrate thresholds against each model and domain before relying on
abstention. RAM and SQLite scan eligible records. The optional
[LanceDB backend](indexed.md) narrows vector candidates before ranking.
[Relevance filtering](retrieval.md) can drop shortlisted hits after ranking.

## Application scopes on 2026-12-21

`Memory.scope` binds the existing client to a host-selected namespace.
It shares storage, validation and ranking with the explicit namespace API.
`get_by_key` resolves the same type and key as a keyed write, so clients
can read a known setting without reconstructing an internal ID or tuning
a search threshold. Neither change needs a schema migration.

The [platform eval](../evals/platform.py) passed 7/7 after reopening SQLite.
It checks a travel preference correction, distinct lessons, fulfillment
rules, filtering and isolation. The live portable eval passed 9/9 with
`embeddinggemma` (85462619ee72) at threshold 0.3. The separate
[coding product](../packages/mem-alive-coding/README.md) passed 9/9
across four MCP processes. See [paired trials](outcomes.md) for results
with an actual model choosing among workflows.

## Earlier verification on 2026-12-21

| Behavior | Evidence |
| --- | --- |
| Offline checks | Python 3.11.16 and 3.14.11 each passed 264 tests, Ruff, ty, all seven offline evals and the release dry run. |
| Global ranking, isolation, retention and keyed replacement | `evals.core --strict` passed 7/7 with fixed vectors. The previous baseline was 5/7. The version scenario now explicitly keys the two writes. |
| Offline media, file input, filters, replay, deletion and restart | `evals.portable` passed 13/13 in SQLite, including a fixture captioner and verified procedure outcomes. |
| Live paraphrases and abstention | `evals.portable --live` passed 9/9 with local Ollama `embeddinggemma:latest` (85462619ee72), threshold 0.3 and top-1 queries for all three types. |
| Conversation integration | The scripted lifecycle passed 14/14. SQLite passed 12/12, hybrid ranking 5/5 and MCP/HTTP 9/9. |
| Upgrade | Verified opening earlier SQLite databases, retaining records and audit history, and reasserting a retired value. |
| Distribution | The [release dry run](../evals/release_workflow.py) built both archives and ran the offline portable eval and both README examples from an isolated wheel. |

### Live repeatability

The earlier extractor sometimes copied context or retained two versions of a
correction. Three 4B trials scored 3/7, 3/7 and 7/7. Two 14B trials scored
5/7 each. The new prompt puts the current messages last and uses the UTC day
without a varying time of day. [Reconciliation](integrations.md#what-a-correction-does)
checks the source, the extracted claim and a matching prior observation
before replacing a value. Model output alone never selects a record to remove.

Run the [repeated live checks](../evals/README.md#repeat-live-evals) with Ollama
0.30.11, temperature 0, thinking disabled and threshold 0.3. Every trial starts
with a fresh SQLite database. Real embeddings use `embeddinggemma` (85462619ee72).

| Eval | Model ID | Trials passing every check |
| --- | --- | --- |
| Portable retrieval | `embeddinggemma` | 5/5 with 9 checks each |
| Conversation | `qwen3:4b` (359d7dd4bcda) | 5/5 with 9 checks each |
| Conversation | `qwen3:4b-16k` (839107ed7441) | 5/5 with 9 checks each |
| Conversation | `qwen3:14b-16k` (d19004a0061d) | 5/5 with 9 checks each |

An additional probe supplied 2027-02-17 as the extraction context date.
Each of the three inference configurations passed all nine checks once.
The 16K names identify local Ollama configurations. Use the stock 4B model
for a fresh installation. The suite checks a database change and a schedule
change, compatible facts, exact duplicate identity, stale results, namespace
isolation, abstention and restart durability. Passing these cases gives no
guarantee about unseen wording, languages or models.

Run the [development commands](../README.md#development) and [eval commands](../evals/README.md)
to reproduce these checks. The travel example is a small end-to-end probe.
See separate results for [retrieval](retrieval.md), [indexed searches](indexed.md)
and [paired agent tasks](outcomes.md). The full event and evidence contract
still needs a product adapter.

### Conversation corrections

On 2026-12-21 the guide's Rome-to-Lima example ranked the old residence
first in three fresh trials on the previous client. Extraction changed the
speaker or copied a nearby fact. The new checks require the corrected home
and unchanged workplace to rank first for their respective questions.
They also cover moving without naming a prior city, switching databases
and moving to a software platform. See the [supported forms](integrations.md#what-a-correction-does).

Recognized changes use a scoped scan of active inferred facts. This avoids
missing an older match or overlooking a second possible home outside the
recent and relevant windows. A short location question has no named entity.
Searching with the corresponding first-person statement prefix prevents
spurious entity matches and empty entity responses from deciding the answer.
The threshold remains 0.3. The existing transaction records the old and new
states together. No schema migration is needed.

With the Ollama versions, model IDs and settings above, all 14 conversation
checks passed in five consecutive fresh trials on stock `qwen3:4b`. Each
local 16K variant also passed all 14 checks in a separate run. Reproduce
with `uv run --locked --package mem-alive --extra agent python -m evals.live`.
These observations cover the specified turns. They do not establish general
contradiction detection.
