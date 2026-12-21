"""One async write and retrieval path for all memory types."""

import asyncio
import heapq
import json
import math
import re
from datetime import UTC, datetime
from typing import get_args
from uuid import uuid4

from ..backend.in_memory_backend import InMemoryBackend
from ..backend.storage_backend_interface import StorageBackend
from ..embedding.embedding_provider import EmbeddingProvider, unit, validate_vectors
from ..schema.memory_schema import Hit, MemoryType, Query
from ..schema.memory_schema import Memory as Record


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def _scope(namespace: str, metadata: dict | None) -> dict:
    _text(namespace, "namespace")
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a JSON object")
    snapshot = json.loads(json.dumps(metadata, allow_nan=False))
    if snapshot != metadata:
        raise ValueError("metadata must round-trip as JSON with string keys")
    return snapshot


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


def _rank(query: Query, records: list[Record], threshold: float) -> list[Hit]:
    terms = _tokens(query.text)
    direction = unit(query.vector) if query.vector is not None else None
    hits = []
    for record in records:
        if not query.matches(record):
            continue
        if direction is None:
            words = _tokens(record.content)
            score = (
                len(terms & words) / math.sqrt(len(terms) * len(words)) if terms and words else 0
            )
        else:
            if record.vector is None or len(record.vector) != len(direction):
                raise ValueError("Embedding dimension differs from the index")
            score = sum(a * b for a, b in zip(direction, unit(record.vector)))
        if math.isclose(score, 1.0, abs_tol=1e-15, rel_tol=0):
            score = 1.0
        if score <= 0 or score < threshold:
            continue
        hits.append(
            Hit(
                record.id,
                record.content,
                record.memory_type,
                record.namespace,
                record.metadata,
                record.created_at,
                min(score, 1.0),
            )
        )

    def order(hit: Hit) -> tuple[float, int, float, str]:
        matches = len(terms & _tokens(hit.content)) if hit.memory_type == "procedural" else 0
        return -hit.score, -matches, -hit.created_at.timestamp(), hit.id

    return heapq.nsmallest(query.top_k, hits, key=order)


class Memory:
    """Portable, scoped memory. Injected storage and embedding clients are caller-owned."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        db: StorageBackend | None = None,
    ) -> None:
        self._db = db if db is not None else InMemoryBackend()
        self._embeddings = embedding_provider

    async def _vector(self, text: str) -> list[float] | None:
        if self._embeddings is None:
            return None
        return validate_vectors(await self._embeddings.embed([text]), 1)[0]

    async def remember(
        self,
        memory_type: MemoryType,
        namespace: str,
        fact: str,
        metadata: dict | None = None,
        *,
        key: str | None = None,
        occurred_at: datetime | None = None,
    ) -> str:
        """Append a memory, or replace a caller-keyed slot within its namespace and kind."""
        if memory_type not in get_args(MemoryType):
            raise ValueError("Unknown memory type")
        attributes = _scope(namespace, metadata)
        content = _text(fact, "fact")
        identifier = str(uuid4()) if key is None else f"{memory_type}:{_text(key, 'key')}"
        timestamp = occurred_at if occurred_at is not None else datetime.now(UTC)
        if not isinstance(timestamp, datetime) or timestamp.utcoffset() is None:
            raise ValueError("occurred_at must be timezone-aware")
        record = Record(
            id=identifier,
            content=content,
            vector=await self._vector(content),
            metadata=attributes,
            memory_type=memory_type,
            namespace=namespace,
            created_at=timestamp,
        )
        await self._db.upsert(record)
        return identifier

    async def recall(
        self,
        namespace: str,
        search_query: str,
        metadata: dict | None = None,
        top_k: int = 5,
        memory_type: MemoryType | None = None,
        *,
        threshold: float = 0.3,
    ) -> list[Hit]:
        """Return at most top_k positive matches across all eligible kinds."""
        if memory_type is not None and memory_type not in get_args(MemoryType):
            raise ValueError("Unknown memory type")
        filters = _scope(namespace, metadata)
        text = _text(search_query, "search_query")
        if type(top_k) is not int or top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if not top_k:
            return []
        query = Query(namespace, text, await self._vector(text), filters, memory_type, top_k)
        records = await self._db.candidates(query)
        return await asyncio.to_thread(_rank, query, records, threshold)

    async def get(self, namespace: str, memory_id: str) -> Record | None:
        """Read one stored snapshot by the id returned from remember."""
        return await self._db.get_memory_by_id(
            _text(namespace, "namespace"), _text(memory_id, "id")
        )

    async def forget(self, namespace: str, memory_id: str) -> None:
        """Remove a record from active recall. A backend may retain audit history."""
        await self._db.delete(_text(namespace, "namespace"), _text(memory_id, "id"))
