"""Conversation memory: extract, retrieve, reconcile, then commit atomically."""

from __future__ import annotations

import asyncio
import builtins
import hashlib
from dataclasses import asdict, replace
from datetime import datetime, timezone
from uuid import uuid4
from weakref import WeakValueDictionary

from ..backend.sqlite_backend import SQLiteBackend
from ..embedding.embedding_provider import EmbeddingProvider, validate_vectors
from ..inference.provider import (
    MAX_TEXT_LENGTH,
    InferenceProvider,
    provider_response,
    validate_entities,
    validate_facts,
    validate_messages,
    validate_summary,
    validate_text,
)
from ..retrieval import lemmas, location_query, rerank
from ..schema.memory_schema import Memory as Record
from ..schema.memory_schema import require_text, snapshot_scope
from .reconciliation import location_statement, parse_change, reconcile


def serialize(record: Record) -> dict:
    """Public memory representation deliberately excludes the embedding."""
    result = asdict(record)
    result.pop("vector")
    result["created_at"] = record.created_at.isoformat()
    result["updated_at"] = record.updated_at.isoformat()
    return result


def _limit(value: int, maximum: int = 1000) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"limit must be between 1 and {maximum}")


class AgentMemory:
    """Async application API shared by Python, MCP, and HTTP adapters.

    SQLite owns atomic persistence and history. Inference is an injected policy.
    Recent context and entity links persist across sessions. Retrieval only
    reranks semantic candidates.
    Separate instances may race: stale updates fail rather than overwrite data.
    """

    def __init__(
        self,
        db: SQLiteBackend,
        embedding_provider: EmbeddingProvider,
        inference: InferenceProvider,
    ) -> None:
        self.db = db
        self.embeddings = embedding_provider
        self.inference = inference
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    def _write_lock(self, namespace: str) -> asyncio.Lock:
        return self._locks.setdefault(namespace, asyncio.Lock())

    async def _embed(self, texts: builtins.list[str]) -> builtins.list[builtins.list[float]]:
        with provider_response("embedding"):
            return validate_vectors(await self.embeddings.embed(texts), len(texts))

    async def _entities(self, texts: builtins.list[str]) -> builtins.list[builtins.list[str]]:
        with provider_response("entity extraction"):
            return validate_entities(await self.inference.extract_entities(texts), len(texts))

    async def _entity_links(self, records: builtins.list[Record]) -> dict:
        if not records:
            return {}
        groups = await self._entities([record.content for record in records])
        names = list(dict.fromkeys(name for group in groups for name in group))
        vectors = await self._embed(names) if names else []
        by_name = dict(zip(names, vectors))
        return {
            record.id: [(name, by_name[name]) for name in group]
            for record, group in zip(records, groups)
        }

    async def _extract(
        self, messages: builtins.list[dict[str, str]], namespace: str, metadata: dict, summary: str
    ) -> tuple[builtins.list[str], builtins.list[Record], str]:
        flattened = "\n".join(message["content"] for message in messages)
        source = flattened.strip() if len(messages) == 1 and messages[0]["role"] == "user" else ""
        change = parse_change(source)
        context = {
            "current_date": datetime.now(timezone.utc).date().isoformat(),
            "conversation_date": metadata.get("conversation_date"),
        }
        candidates = []
        if change:
            # Check ambiguity across the scope, even outside the model's context window.
            candidates = await self.db.inferred_facts(namespace, metadata)
            if change.relocation:
                context["proposed_residence"] = change.current
        elif not location_statement(source):
            # Bound only the retrieval window; extraction receives every input turn.
            query_vector = (await self._embed([flattened[-MAX_TEXT_LENGTH:]]))[0]
            relevant = await self.db.search(namespace, query_vector, {}, top_k=10)
            recent = await self.db.recent_memories(namespace, limit=10)
            context.update(
                summary=summary,
                recent_messages=await self.db.recent_messages(namespace),
                relevant_memories=[r.memory.content for r in relevant],
                recent_memories=[r.content for r in recent],
            )
        with provider_response("extraction"):
            facts = validate_facts(await self.inference.extract(messages, context=context))
        facts, retired = reconcile(source, facts, change, candidates)
        with provider_response("summary"):
            summary = validate_summary(await self.inference.summarize(summary, messages))
        return facts, retired, summary

    async def add(
        self,
        messages: builtins.list[dict[str, str]],
        namespace: str,
        metadata: dict | None = None,
        infer: bool = True,
    ) -> builtins.list[dict]:
        """Extract with recent context, deduplicate exact text, atomically add facts.

        Unambiguous explicit corrections supersede the old fact without erasing it.
        infer=False stores raw text without any language-model calls.
        """
        metadata = snapshot_scope(namespace, metadata)
        if not isinstance(infer, bool):
            raise ValueError("infer must be a boolean")
        validate_messages(messages, infer=infer)
        messages = [message.copy() for message in messages]
        generation = await self.db.purge_generation(namespace)
        async with self._write_lock(namespace):
            revision = await self.db.revision(namespace)
            summary = await self.db.get_summary(namespace)
            retired: builtins.list[Record] = []
            if infer:
                facts, retired, summary = await self._extract(
                    messages, namespace, metadata, summary
                )
            else:
                facts = [message["content"] for message in messages]
            writes: builtins.list[Record] = []
            events: builtins.list[dict] = []
            # Exact text and metadata define identity within a namespace.
            for fact in dict.fromkeys(facts):
                digest = hashlib.sha256(fact.encode()).hexdigest()
                existing = await self.db.find_by_hash(namespace, digest, metadata=metadata)
                if existing is not None:
                    events.append({"event": "NONE", "memory": serialize(existing)})
                    continue
                writes.append(
                    Record(
                        id=str(uuid4()),
                        content=fact,
                        vector=[],
                        namespace=namespace,
                        metadata=metadata,
                        memory_type="semantic",
                        content_hash=digest,
                        inferred=infer,
                        keywords=lemmas(fact),
                    )
                )
            if writes:
                vectors = await self._embed([record.content for record in writes])
                for record, vector in zip(writes, vectors):
                    record.vector = vector
            entities = await self._entity_links(writes) if infer else {}
            superseded = [
                replace(record, superseded=True, updated_at=datetime.now(timezone.utc))
                for record in retired
            ]
            await self.db.apply_changes(
                superseded + writes,
                [],
                namespace_revision=(namespace, revision),
                purge_generation=(namespace, generation),
                messages=messages,
                context_namespace=namespace,
                summary=summary,
                entities=entities,
            )
            return events + [{"event": "ADD", "memory": serialize(record)} for record in writes]

    async def search(
        self,
        query: str,
        namespace: str,
        limit: int = 10,
        metadata: dict | None = None,
        threshold: float = 0.3,
    ) -> builtins.list[dict]:
        """Rerank max(4*K,60) semantic candidates with BM25 and entity boosts."""
        filters = snapshot_scope(namespace, metadata)
        validate_text(query, "query")
        _limit(limit)
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        location = location_query(query)
        query = location or query
        vector = (await self._embed([query]))[0]
        candidates = await self.db.search(namespace, vector, filters, top_k=max(4 * limit, 60))
        if not candidates:
            return []
        names = [] if location else (await self._entities([query]))[0][:8]
        entity_hits = []
        if names:
            for entity_vector in await self._embed(names):
                entity_hits.extend(await self.db.entity_search(namespace, entity_vector, top_k=500))
        ranked = rerank(query, candidates, entity_hits)
        return [
            {**serialize(hit.memory), **components}
            for hit, components in ranked
            if components["score"] >= threshold
        ][:limit]

    async def get(self, memory_id: str, namespace: str) -> dict | None:
        record = await self.db.get_memory_by_id(require_text(namespace, "namespace"), memory_id)
        return serialize(record) if record else None

    async def list(
        self,
        namespace: str,
        limit: int = 100,
        offset: int = 0,
        metadata: dict | None = None,
    ) -> builtins.list[dict]:
        _limit(limit)
        return [
            serialize(record)
            for record in await self.db.list_memories(
                namespace, metadata=snapshot_scope(namespace, metadata), limit=limit, offset=offset
            )
        ]

    async def update(self, memory_id: str, content: str, namespace: str) -> dict:
        namespace = require_text(namespace, "namespace")
        validate_text(content, "content")
        generation = await self.db.purge_generation(namespace)
        async with self._write_lock(namespace):
            record = await self.db.get_memory_by_id(namespace, memory_id)
            if record is None:
                raise KeyError(memory_id)
            if memory_id.startswith("outcome:"):
                raise ValueError("Verified procedures require a new key when the steps change")
            vector = (await self._embed([content]))[0]
            updated = replace(
                record,
                content=content,
                vector=vector,
                inferred=False,
                content_hash=hashlib.sha256(content.encode()).hexdigest(),
                keywords=lemmas(content),
                updated_at=datetime.now(timezone.utc),
            )
            entities = await self._entity_links([updated])
            await self.db.apply_changes(
                [updated],
                [],
                expected=[record],
                entities=entities,
                purge_generation=(namespace, generation),
            )
            return serialize(updated)

    async def delete(self, memory_id: str, namespace: str) -> None:
        await self.db.delete(require_text(namespace, "namespace"), memory_id)

    async def purge_namespace(self, namespace: str) -> None:
        """Erase this scope's memories, history, entity links and conversation context."""
        await self.db.purge_namespace(namespace)

    async def history(self, memory_id: str, namespace: str) -> builtins.list[dict]:
        return await self.db.history(require_text(namespace, "namespace"), memory_id)

    async def aclose(self) -> None:
        try:
            close = getattr(self.inference, "aclose", None)
            if close:
                await close()
        finally:
            try:
                close = getattr(self.embeddings, "aclose", None)
                if close:
                    await close()
            finally:
                await self.db.aclose()

    async def __aenter__(self) -> "AgentMemory":
        return self

    async def __aexit__(self, *args) -> None:
        await self.aclose()
