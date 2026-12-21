"""Optional local vector index for the portable client."""

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from typing import Any, Self

from ..embedding.embedding_provider import unit
from ..schema.memory_schema import Memory, Query
from .codec import decode, encode


def _attributes(metadata: dict) -> list[str]:
    # Each key and its complete JSON value form one exact filter token.
    return [json.dumps([k, v], sort_keys=True, allow_nan=False) for k, v in metadata.items()]


class LanceDBBackend:
    """Use as an async context manager. One embedding space and writer per directory."""

    def __init__(self, path: str | Path, *, dimension: int):
        if type(dimension) is not int or dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        self._path = Path(path)
        self._dimension = dimension
        self._connection: Any = None
        self._table: Any = None
        self._writer = asyncio.Lock()

    async def __aenter__(self) -> Self:
        try:
            import lancedb
            import pyarrow as pa
        except ImportError as exc:
            raise ImportError("Install 'mem-alive[lancedb]' to use LanceDBBackend") from exc

        schema = pa.schema(
            [
                ("namespace", pa.string()),
                ("id", pa.string()),
                ("kind", pa.string()),
                ("active", pa.bool_()),
                ("attributes", pa.string()),
                ("vector", pa.list_(pa.float32(), self._dimension)),
                ("payload", pa.string()),
            ]
        )
        self._connection = await lancedb.connect_async(
            self._path, read_consistency_interval=timedelta(0)
        )
        try:
            self._table = await self._connection.create_table(
                "memories", schema=schema, exist_ok=True
            )
        except BaseException:
            self._connection.close()
            raise
        return self

    async def __aexit__(self, *args) -> None:
        self._table.close()
        self._connection.close()

    def _vector(self, vector: list[float] | None) -> list[float]:
        if vector is None or len(vector) != self._dimension:
            raise ValueError("Expected an embedding matching the index dimension")
        return unit(vector)

    async def upsert(self, memory: Memory) -> None:
        await self.upsert_many([memory])

    async def upsert_many(self, memories: list[Memory]) -> None:
        """Import a batch of distinct records in one merge."""
        if not memories:
            return
        rows = await asyncio.to_thread(self._rows, memories)
        async with self._writer:
            await (
                self._table.merge_insert(["namespace", "id"])
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(rows)
            )

    def _rows(self, memories: list[Memory]) -> list[dict]:
        if len({(m.namespace, m.id) for m in memories}) != len(memories):
            raise ValueError("Duplicate memory in batch")
        return [
            dict(
                namespace=m.namespace,
                id=m.id,
                kind=m.memory_type,
                active=not m.superseded,
                attributes="\n".join(["", *_attributes(m.metadata), ""]),
                vector=self._vector(m.vector),
                payload=encode(m),
            )
            for m in memories
        ]

    async def create_index(self) -> None:
        """Build or refresh the approximate cosine index after bulk ingestion."""
        from lancedb.index import IvfFlat

        async with self._writer:
            await self._table.create_index(
                "vector", config=IvfFlat(distance_type="cosine"), replace=True
            )

    async def candidates(self, query: Query) -> list[Memory]:
        from lancedb.expr import col

        where = (col("namespace") == query.namespace) & col("active")
        if query.memory_type:
            where &= col("kind") == query.memory_type
        for token in _attributes(query.metadata):
            where &= col("attributes").contains(f"\n{token}\n")
        results = await (
            self._table.vector_search(self._vector(query.vector))
            .distance_type("cosine")
            .where(where)
            .select(["payload", "_distance"])
            .limit(max(4 * query.top_k, 32))
            .to_arrow()
        )
        return [decode(payload) for payload in results["payload"].to_pylist()]

    async def get_memory_by_id(self, namespace: str, id: str) -> Memory | None:
        from lancedb.expr import col

        where = (col("namespace") == namespace) & (col("id") == id)
        rows = await self._table.query().where(where).select(["payload"]).limit(1).to_arrow()
        return decode(rows["payload"][0].as_py()) if len(rows) else None

    async def delete(self, namespace: str, id: str) -> None:
        from lancedb.expr import col

        async with self._writer:
            await self._table.delete((col("namespace") == namespace) & (col("id") == id))
