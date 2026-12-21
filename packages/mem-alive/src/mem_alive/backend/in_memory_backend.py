"""Process-local storage. Each operation is atomic within a single event loop."""

import asyncio
import hashlib
from copy import deepcopy

from ..embedding.embedding_provider import unit
from ..schema.memory_schema import Memory, Query, SearchResult, require_text
from .storage_backend_interface import ConcurrentWriteError


class InMemoryBackend:
    def __init__(self) -> None:
        self._records: dict[tuple[str, str], Memory] = {}
        self._dimension: int | None = None
        self._generations: dict[bytes, int] = {}

    def _check_dimension(self, vector: list[float] | None) -> None:
        if self._dimension is not None and len(vector or []) != self._dimension:
            raise ValueError("Embedding dimension differs from the index")

    async def purge_generation(self, namespace: str) -> int:
        return self._generations.get(hashlib.sha256(namespace.encode()).digest(), 0)

    async def purge_namespace(self, namespace: str) -> None:
        """Erase all snapshots in this scope and invalidate pending writes."""
        require_text(namespace, "namespace")
        key = hashlib.sha256(namespace.encode()).digest()
        self._generations[key] = self._generations.get(key, 0) + 1
        self._records = {k: record for k, record in self._records.items() if k[0] != namespace}

    async def upsert(self, memory: Memory, *, generation: int | None = None) -> None:
        if generation is not None and await self.purge_generation(memory.namespace) != generation:
            raise ConcurrentWriteError("Namespace was purged during the write")
        if memory.vector is not None:
            unit(memory.vector)
        self._check_dimension(memory.vector)
        self._records[memory.namespace, memory.id] = deepcopy(memory)
        self._dimension = len(memory.vector or [])

    async def get_memory_by_id(self, namespace: str, id: str) -> Memory | None:
        return deepcopy(self._records.get((namespace, id)))

    async def delete(self, namespace: str, id: str) -> None:
        self._records.pop((namespace, id), None)

    async def candidates(self, query: Query) -> list[Memory]:
        self._check_dimension(query.vector)
        # Upserts replace whole snapshots, so filtering and copying can run off-loop.
        records = tuple(self._records.values())
        return await asyncio.to_thread(lambda: [deepcopy(m) for m in records if query.matches(m)])

    async def search(
        self, namespace: str, vector: list[float], metadata: dict, top_k: int = 50
    ) -> list[SearchResult]:
        """Raw cosine search for callers using the vector store directly."""
        if top_k < 0:
            raise ValueError("top_k must be nonnegative")
        direction = unit(vector)
        records = await self.candidates(Query(namespace, "", vector, metadata, None, top_k))
        results = [
            SearchResult(m, sum(a * b for a, b in zip(direction, unit(m.vector or []))))
            for m in records
        ]
        return sorted(results, key=lambda r: (-r.score, r.memory.id))[:top_k]
