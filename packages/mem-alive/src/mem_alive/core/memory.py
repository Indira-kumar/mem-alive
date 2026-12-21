"""One async write and retrieval path for all memory types."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import get_args
from uuid import uuid4

from ..backend.in_memory_backend import InMemoryBackend
from ..backend.sqlite_backend import SQLiteBackend
from ..backend.storage_backend_interface import StorageBackend
from ..embedding.embedding_provider import EmbeddingProvider, validate_vectors
from ..schema.memory_schema import (
    Hit,
    MemoryType,
    Query,
    outcome_status,
    require_text,
    snapshot_scope,
    tracked_outcome,
)
from ..schema.memory_schema import Memory as Record
from ..sources import Extractor, Source, extract
from .ranking import rank

RelevanceFilter = Callable[[str, list[str]], Awaitable[list[bool]]]


def _check_type(memory_type: MemoryType) -> None:
    if memory_type not in get_args(MemoryType):
        raise ValueError("Unknown memory type")


def _keyed_id(memory_type: MemoryType, key: str) -> str:
    return f"{memory_type}:{require_text(key, 'key')}"


class Memory:
    """Portable, scoped memory. Injected storage and embedding clients are caller-owned."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        db: StorageBackend | None = None,
        *,
        extractors: Mapping[str, Extractor] | None = None,
    ) -> None:
        self._db = db if db is not None else InMemoryBackend()
        self._embeddings = embedding_provider
        self._extractors = {kind.lower(): fn for kind, fn in (extractors or {}).items()}

    def scope(self, namespace: str) -> "ScopedMemory":
        """Bind one host-authorized namespace without changing this shared client."""
        return ScopedMemory(self, namespace)

    async def _content(self, source: Source) -> str:
        return require_text(await extract(source, self._extractors), "extracted text")

    async def _vector(self, text: str) -> list[float] | None:
        if self._embeddings is None:
            return None
        return validate_vectors(await self._embeddings.embed([text]), 1)[0]

    async def remember(
        self,
        memory_type: MemoryType,
        namespace: str,
        fact: str | Source,
        metadata: dict | None = None,
        *,
        key: str | None = None,
        occurred_at: datetime | None = None,
    ) -> str:
        """Append a memory, or replace a caller-keyed slot within its namespace and kind."""
        _check_type(memory_type)
        attributes = snapshot_scope(namespace, metadata)
        identifier = str(uuid4()) if key is None else _keyed_id(memory_type, key)
        timestamp = occurred_at if occurred_at is not None else datetime.now(UTC)
        if not isinstance(timestamp, datetime) or timestamp.utcoffset() is None:
            raise ValueError("occurred_at must be timezone-aware")
        source = fact if isinstance(fact, Source) else Source(fact)
        db = self._db
        upsert = db.upsert
        if isinstance(db, (InMemoryBackend, SQLiteBackend)):
            upsert = partial(db.upsert, generation=await db.purge_generation(namespace))
        content = await self._content(source)
        record = Record(
            id=identifier,
            content=content,
            vector=await self._vector(content),
            metadata=attributes,
            memory_type=memory_type,
            namespace=namespace,
            created_at=timestamp,
            source=source.uri,
            media_type=source.media_type.lower(),
        )
        await upsert(record)
        return identifier

    async def record_outcome(
        self,
        namespace: str,
        key: str,
        procedure: str,
        *,
        attempt_id: str,
        success: bool,
    ) -> Record | None:
        """Track verified outcomes for one immutable procedure in RAM or SQLite.

        One success creates a candidate, two independent successes establish it.
        Failures before the first success create no recommendation. Later failures
        remain visible alongside successes. Supply stable, host-verified attempt IDs.
        """
        require_text(namespace, "namespace")
        identifier = "outcome:" + require_text(key, "key")
        require_text(procedure, "procedure")
        require_text(attempt_id, "attempt_id")
        if type(success) is not bool:
            raise ValueError("success must be a boolean")
        db = self._db
        if not isinstance(db, (InMemoryBackend, SQLiteBackend)):
            raise NotImplementedError("Recording outcomes requires RAM or SQLite")
        revision = (
            await db.revision(namespace)
            if isinstance(db, SQLiteBackend)
            else await db.purge_generation(namespace)
        )
        record = await self.get(namespace, identifier)
        vector = None
        if record is None:
            if not success:
                return None
            vector = await self._vector(procedure)
            # Another coroutine may have written the first observation during embedding.
            record = await self.get(namespace, identifier)
        if record is None:
            record = Record(
                identifier, procedure, vector, {"attempts": {}}, "procedural", namespace
            )
        elif record.memory_type != "procedural" or tracked_outcome(record.metadata) is None:
            raise ValueError("Invalid stored procedure evidence")
        if record.content != procedure:
            raise ValueError("Use a new key when the procedure changes")
        attempts = record.metadata["attempts"]
        if attempt_id in attempts:
            if attempts[attempt_id] != success:
                raise ValueError("Conflicting result for an existing attempt")
            return record
        attempts[attempt_id] = success
        record.metadata["status"] = outcome_status(sum(attempts.values()))
        record.updated_at = datetime.now(UTC)
        if isinstance(db, SQLiteBackend):
            await db.apply_changes([record], [], namespace_revision=(namespace, revision))
        else:
            await db.upsert(record, generation=revision)
        return record

    async def recall(
        self,
        namespace: str,
        search_query: str | Source,
        metadata: dict | None = None,
        top_k: int = 5,
        memory_type: MemoryType | None = None,
        *,
        threshold: float = 0.3,
        relevance_filter: RelevanceFilter | None = None,
    ) -> list[Hit]:
        """Rank up to top_k matches, optionally filtering the shortlist.

        The async filter receives the query and ranked texts. Return one boolean
        per text in order. Rejected hits are not replaced. Errors propagate.
        """
        if memory_type is not None:
            _check_type(memory_type)
        filters = snapshot_scope(namespace, metadata)
        if type(top_k) is not int or top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if not top_k:
            return []
        text = await self._content(
            search_query if isinstance(search_query, Source) else Source(search_query)
        )
        query = Query(namespace, text, await self._vector(text), filters, memory_type, top_k)
        records = await self._db.candidates(query)
        hits = await asyncio.to_thread(rank, query, records, threshold)
        if relevance_filter is None or not hits:
            return hits
        keep = await relevance_filter(text, [hit.content for hit in hits])
        if (
            not isinstance(keep, list)
            or len(keep) != len(hits)
            or not all(isinstance(flag, bool) for flag in keep)
        ):
            raise ValueError("relevance_filter must return one boolean per hit")
        return [hit for hit, accepted in zip(hits, keep) if accepted]

    async def get(self, namespace: str, memory_id: str) -> Record | None:
        """Read one stored snapshot by the id returned from remember."""
        record = await self._db.get_memory_by_id(
            require_text(namespace, "namespace"), require_text(memory_id, "id")
        )
        if record is None or record.namespace != namespace or record.id != memory_id:
            return None
        return record

    async def get_by_key(self, namespace: str, memory_type: MemoryType, key: str) -> Record | None:
        """Look up an active keyed write without embedding a query or ranking hits."""
        _check_type(memory_type)
        record = await self.get(namespace, _keyed_id(memory_type, key))
        if record is None or record.superseded or record.memory_type != memory_type:
            return None
        return record

    async def forget(self, namespace: str, memory_id: str) -> None:
        """Remove a record from active recall. A backend may retain audit history."""
        await self._db.delete(require_text(namespace, "namespace"), require_text(memory_id, "id"))

    async def purge_namespace(self, namespace: str) -> None:
        """Erase an entire namespace, including retained history and conversation context."""
        require_text(namespace, "namespace")
        purge = getattr(self._db, "purge_namespace", None)
        if purge is None:
            raise NotImplementedError("Storage backend does not support namespace erasure")
        await purge(namespace)


@dataclass(frozen=True, slots=True)
class ScopedMemory:
    """A namespace-bound view from Memory.scope. Shares the parent’s storage and providers."""

    _memory: Memory
    namespace: str

    def __post_init__(self) -> None:
        require_text(self.namespace, "namespace")

    async def remember(
        self,
        memory_type: MemoryType,
        content: str | Source,
        *,
        key: str | None = None,
        metadata: dict | None = None,
        occurred_at: datetime | None = None,
    ) -> str:
        """Append an observation, or replace the value for this kind and key."""
        return await self._memory.remember(
            memory_type, self.namespace, content, metadata, key=key, occurred_at=occurred_at
        )

    async def recall(
        self,
        query: str | Source,
        *,
        metadata: dict | None = None,
        top_k: int = 5,
        memory_type: MemoryType | None = None,
        threshold: float = 0.3,
        relevance_filter: RelevanceFilter | None = None,
    ) -> list[Hit]:
        """Rank matching memories within this namespace."""
        return await self._memory.recall(
            self.namespace,
            query,
            metadata,
            top_k,
            memory_type,
            threshold=threshold,
            relevance_filter=relevance_filter,
        )

    async def get(self, memory_id: str) -> Record | None:
        """Read a snapshot by the ID returned from remember."""
        return await self._memory.get(self.namespace, memory_id)

    async def get_by_key(self, memory_type: MemoryType, key: str) -> Record | None:
        """Read the current value of a known key, or None if absent."""
        return await self._memory.get_by_key(self.namespace, memory_type, key)

    async def forget(self, memory_id: str) -> None:
        """Remove one record from active recall. Audit history may remain."""
        await self._memory.forget(self.namespace, memory_id)

    async def record_outcome(
        self, key: str, procedure: str, *, attempt_id: str, success: bool
    ) -> Record | None:
        """Track an independently observed attempt in RAM or SQLite."""
        return await self._memory.record_outcome(
            self.namespace, key, procedure, attempt_id=attempt_id, success=success
        )
