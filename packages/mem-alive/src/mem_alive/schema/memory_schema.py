"""Shared, serializable storage records and the portable recall interface."""

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

MemoryType = Literal["semantic", "episodic", "procedural"]


def require_text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def snapshot_scope(namespace: str, metadata: dict | None) -> dict:
    require_text(namespace, "namespace")
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a JSON object")
    try:
        snapshot = json.loads(json.dumps(metadata, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("metadata must be a JSON object with finite values") from exc
    if snapshot != metadata:
        raise ValueError("metadata must round-trip as JSON with string keys")
    return snapshot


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
    inferred: bool = False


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
class ProcedureOutcome:
    """Aggregate evidence from record_outcome, without individual attempt IDs."""

    status: Literal["candidate", "established"]
    attempts: int
    successes: int


def outcome_status(successes: int) -> Literal["candidate", "established"]:
    return "established" if successes >= 2 else "candidate"


def tracked_outcome(metadata: dict) -> ProcedureOutcome | None:
    """Imported records may lack evidence or contain inconsistent status labels."""
    attempts = metadata.get("attempts")
    if not isinstance(attempts, dict) or not all(
        isinstance(key, str) and key.strip() and isinstance(value, bool)
        for key, value in attempts.items()
    ):
        return None
    successes = sum(attempts.values())
    status = outcome_status(successes)
    if not successes or metadata.get("status") != status:
        return None
    return ProcedureOutcome(status, len(attempts), successes)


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

    @property
    def outcome(self) -> ProcedureOutcome | None:
        """Distinguish tracked procedures from ordinary writes with arbitrary metadata."""
        if self.memory_type != "procedural" or not self.id.startswith("outcome:"):
            return None
        return tracked_outcome(self.metadata)


@dataclass
class SearchResult:
    memory: Memory
    score: float
