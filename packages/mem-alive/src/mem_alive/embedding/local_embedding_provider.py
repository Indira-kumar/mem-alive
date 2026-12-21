from __future__ import annotations

from typing import TYPE_CHECKING, Self

from ..inference.provider import validate_endpoint
from .embedding_provider import validate_vectors

if TYPE_CHECKING:
    import httpx


class LocalEmbeddingProvider:
    """Ollama embeddings with explicit timeouts and validated model responses."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "embeddinggemma",
        timeout: float = 120,
        client: httpx.AsyncClient | None = None,
    ):
        import httpx

        validate_endpoint(base_url, model, timeout)
        self.timeout = timeout
        self.url = base_url
        self.model = model
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = await self.client.post(
            f"{self.url.rstrip('/')}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=self.timeout,
        )
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict) or "embeddings" not in body:
            raise ValueError("Invalid embedding response")
        return validate_vectors(body["embeddings"], len(texts))

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args) -> None:
        await self.aclose()

    async def aclose(self):
        if self._owns_client:
            await self.client.aclose()
