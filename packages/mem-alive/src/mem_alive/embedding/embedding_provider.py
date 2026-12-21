import math
from typing import Protocol


class EmbeddingProvider(Protocol):
    """Implement only embed. The application owns the provider's lifetime."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one finite, nonzero vector per input, in order."""
        ...


def unit(vector: list[float]) -> list[float]:
    if not isinstance(vector, list) or any(
        isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
        for x in vector
    ):
        raise ValueError("Invalid embedding: must contain finite numbers")
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        raise ValueError("Invalid embedding: must have a finite nonzero norm")
    return [x / norm for x in vector]


def validate_vectors(vectors: list[list[float]], count: int) -> list[list[float]]:
    if not isinstance(vectors, list) or len(vectors) != count:
        raise ValueError("Invalid embedding: provider returned the wrong number of vectors")
    for vector in vectors:
        unit(vector)
        if len(vector) != len(vectors[0]):
            raise ValueError("Invalid embedding: dimensions differ")
    return vectors
