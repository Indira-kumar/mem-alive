from typing import Protocol

from ..schema.memory_schema import Memory, Query


class ConcurrentWriteError(RuntimeError):
    """The namespace or record changed before this write could commit."""


class StorageBackend(Protocol):
    """Store snapshots by (namespace, id). Reads return detached values."""

    async def upsert(self, memory: Memory) -> None:
        """Atomically insert or replace a single record."""
        ...

    async def candidates(self, query: Query) -> list[Memory]:
        """Scope before truncation. Exact stores return all eligible records."""
        ...

    async def get_memory_by_id(self, namespace: str, id: str) -> Memory | None: ...

    async def delete(self, namespace: str, id: str) -> None: ...
