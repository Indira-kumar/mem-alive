"""Shared, serializable storage records and the portable recall interface."""

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

MemoryType = Literal["semantic", "episodic", "procedural"]


def matches_metadata(metadata: dict, filters: dict) -> bool:
    """JSON equality distinguishes booleans from numbers, including in nested fields."""
    return all(
        key in metadata
        and json.dumps(metadata[key], sort_keys=True) == json.dumps(value, sort_keys=True)
        for key, value in filters.items()
    )


@dataclass
class Memory:
    """Storage snapshot. A missing vector denotes a lexical index."""

    id: str
    content: str
    vector: list[float] | None
    metadata: dict
    memory_type: MemoryType
    namespace: str
    superseded: bool = False
    content_hash: str = ""
    keywords: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    source: str | None = None
    media_type: str = "text/plain"


@dataclass(frozen=True)
class Query:
    """Eligible records for one search. Backends can use the vector for candidate selection."""

    namespace: str
    text: str
    vector: list[float] | None
    metadata: dict
    memory_type: MemoryType | None
    top_k: int

    def matches(self, record: Memory) -> bool:
        return (
            record.namespace == self.namespace
            and not record.superseded
            and (self.memory_type is None or record.memory_type == self.memory_type)
            and matches_metadata(record.metadata, self.metadata)
        )


@dataclass(frozen=True)
class Hit:
    """A scored, scoped result, without storage internals."""

    id: str
    content: str
    memory_type: MemoryType
    namespace: str
    metadata: dict
    created_at: datetime
    score: float
    source: str | None
    media_type: str


@dataclass
class SearchResult:
    memory: Memory
    score: float
