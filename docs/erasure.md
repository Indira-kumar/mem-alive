# Erasing a namespace

Use `forget(namespace, id)` on `Memory` or `delete(id, namespace)` on
`AgentMemory` to stop recalling one record. SQLite retains its revision
history. Recent messages and summaries may still include that text in the
next extraction request.

For an account or project reset, call `purge_namespace` from trusted host
code after authorizing the exact namespace. Stop accepting writes for that
namespace first. The operation erases **every** user's data in that
namespace, regardless of metadata. It has no undo.

```python
from mem_alive import Memory, SQLiteBackend

async def erase_account(path: str, authorized_namespace: str) -> None:
    async with SQLiteBackend(path) as db:
        await Memory(db=db).purge_namespace(authorized_namespace)
```

An existing `AgentMemory` or `Memory` client can call the same method.
The built-in SQLite store removes active and superseded records, vectors,
entity links, audit history (including deleted records), messages and the
summary in one transaction. The in-memory store drops all matching
snapshots. Both stores accept new writes to the namespace after erasure.
The optional LanceDB backend retains previous versions and does not support
this operation. The MCP and HTTP adapters do not expose it. Custom stores must
provide their own async `purge_namespace(namespace)` method and concurrency
guarantees. An unsupported store raises `NotImplementedError`.

## Concurrency and retention

The stores keep a SHA-256 digest of the exact namespace and a counter so
a write that captured state before the purge cannot commit it afterwards.
This applies even if another client immediately reuses the namespace.
Discard stale writes that raise `ConcurrentWriteError`. Retrying the same
payload can restore erased content. Use opaque namespace IDs because a
predictable identifier can be matched to its digest.

This is logical erasure. Embedding model and dimension settings remain
database-wide. Callers control copies already returned, ongoing requests,
model provider logs, original files and backups. SQLite pages and WAL files
can retain bytes after deletion.

Run `python -m evals.sqlite` for restart and isolation checks. The
[erasure tests](../packages/mem-alive/tests/test_erasure.py) check rollback,
concurrent writes and what the next inference request receives.
