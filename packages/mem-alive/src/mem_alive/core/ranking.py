"""Rank eligible observations in one pass, independent of the storage engine."""

import heapq
import math
import re
from collections.abc import Iterator

from ..embedding.embedding_provider import unit
from ..schema.memory_schema import Hit, Memory, Query

_STOP_WORDS = frozenset(
    "a an and are at be by can did do does for from how i in is it me my of on or should "
    "the to was were what when where which who why with you your".split()
)


def _terms(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold())) - _STOP_WORDS


def _lexical(terms: set[str], text: str) -> float:
    words = _terms(text)
    overlap = len(terms & words)
    if not overlap:
        return 0.0
    # Query coverage keeps a rare exact term useful even in a long document.
    coverage = overlap / len(terms)
    cosine = overlap / math.sqrt(len(terms) * len(words))
    return (coverage + cosine) / 2


def _cosine(direction: list[float], vector: list[float] | None) -> float:
    if vector is None or len(vector) != len(direction):
        raise ValueError("Embedding dimension differs from the index")
    score = math.fsum(a * b for a, b in zip(direction, unit(vector)))
    return 1.0 if math.isclose(score, 1.0, rel_tol=1e-15) else score


def rank(query: Query, records: list[Memory], threshold: float) -> list[Hit]:
    terms = _terms(query.text)
    direction = unit(query.vector) if query.vector is not None else None

    def eligible() -> Iterator[Hit]:
        for record in records:
            if not query.matches(record):
                continue
            score = (
                _lexical(terms, record.content)
                if direction is None
                else _cosine(direction, record.vector)
            )
            if score > 0 and score >= threshold:
                yield Hit(
                    id=record.id,
                    content=record.content,
                    memory_type=record.memory_type,
                    namespace=record.namespace,
                    metadata=record.metadata,
                    created_at=record.created_at,
                    score=score,
                    source=record.source,
                    media_type=record.media_type,
                )

    def order(hit: Hit) -> tuple[float, int, float, str]:
        matches = len(terms & _terms(hit.content)) if hit.memory_type == "procedural" else 0
        return -hit.score, -matches, -hit.created_at.timestamp(), hit.id

    return heapq.nsmallest(query.top_k, eligible(), key=order)
