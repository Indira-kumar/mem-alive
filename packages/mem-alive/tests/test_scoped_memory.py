import asyncio
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from mem_alive import InMemoryBackend, Memory, Record, ScopedMemory, Source, SQLiteBackend


@pytest.fixture(params=["ram", "sqlite"])
async def memory(request, tmp_path):
    if request.param == "ram":
        yield Memory()
    else:
        async with SQLiteBackend(tmp_path / "app.sqlite3") as db:
            yield Memory(db=db)


async def test_concurrent_scopes_and_parent_share_only_intended_records(memory):
    first, second = memory.scope("a"), memory.scope("a ")
    assert isinstance(first, ScopedMemory)
    ids = await asyncio.gather(
        first.remember("semantic", "Spanish", key="language"),
        second.remember("semantic", "French", key="language"),
        first.remember("procedural", "Ask before translating", key="language"),
    )
    assert ids[0] == ids[1] != ids[2]
    assert await memory.get_by_key("a", "semantic", "language") == await first.get(ids[0])
    await memory.remember("semantic", "a", "English", key="language")
    assert (await first.get_by_key("semantic", "language")).content == "English"
    await first.forget(ids[0])
    assert await first.get_by_key("semantic", "language") is None
    assert (await second.get_by_key("semantic", "language")).content == "French"
    assert (await first.get_by_key("procedural", "language")).id == ids[2]


async def test_scope_preserves_filters_provenance_and_ranking_options(memory):
    scope = memory.scope("class")
    when = datetime(2025, 6, 1, tzinfo=UTC)
    source = Source({"lesson": "fractions"}, "application/json", uri="lesson:4")
    event = await scope.remember("episodic", source, metadata={"unit": 1}, occurred_at=when)
    await scope.remember("episodic", "fractions", metadata={"unit": 2})
    await scope.remember("semantic", "fractions", metadata={"unit": 1})
    accept = AsyncMock(return_value=[True])
    (hit,) = await scope.recall(
        Source("fractions"),
        metadata={"unit": 1},
        memory_type="episodic",
        top_k=1,
        relevance_filter=accept,
    )
    assert (hit.id, hit.source, hit.created_at) == (event, source.uri, when)
    accept.assert_awaited_once_with("fractions", [hit.content])
    assert await scope.recall("lesson", threshold=1) == []
    assert await scope.recall("lesson", top_k=0) == []


async def test_outcomes_stay_in_the_bound_scope(memory):
    scope = memory.scope("library")
    record = await scope.record_outcome(
        "renew", "Scan card before renewal", attempt_id="a", success=True
    )
    assert record and record.metadata["status"] == "candidate"
    assert await memory.scope("cafe").get(record.id) is None
    assert await scope.get(record.id) == record


def test_scope_is_fixed_and_nonblank():
    with pytest.raises(ValueError, match="namespace"):
        Memory().scope(" ")
    with pytest.raises(FrozenInstanceError):
        setattr(Memory().scope("a"), "namespace", "b")


async def test_exact_lookup_never_calls_models_or_returns_inactive_or_mistyped_records():
    db = InMemoryBackend()
    embedding = AsyncMock()
    scope = Memory(embedding, db).scope("team")
    record = Record("semantic:topic", "hello", None, {}, "semantic", "team")
    await db.upsert(record)
    assert await scope.get_by_key("semantic", "topic") == record
    record.superseded = True
    await db.upsert(record)
    assert await scope.get_by_key("semantic", "topic") is None
    record.superseded, record.memory_type = False, "episodic"
    await db.upsert(record)
    assert await scope.get_by_key("semantic", "topic") is None
    with pytest.raises(ValueError, match="key"):
        await scope.get_by_key("semantic", " ")
    with pytest.raises(ValueError, match="type"):
        await scope.get_by_key("outcome", "a")  # ty: ignore[invalid-argument-type]
    embedding.embed.assert_not_called()
