from unittest.mock import AsyncMock

import pytest
from mem_alive import (
    AgentMemory,
    ConcurrentWriteError,
    InMemoryBackend,
    Memory,
    ProcedureOutcome,
    Record,
    SQLiteBackend,
)

STEPS = "If the worker is stalled, restart it and verify queue progress."


@pytest.fixture(params=["ram", "sqlite"])
async def store(request, tmp_path):
    if request.param == "ram":
        yield InMemoryBackend()
    else:
        async with SQLiteBackend(tmp_path / "test.db") as db:
            yield db


async def test_outcomes_are_scoped_idempotent_and_bound_to_the_steps(store):
    client = Memory(db=store)

    async def record(attempt, ok=True, steps=STEPS):
        return await client.record_outcome("ops", "queue", steps, attempt_id=attempt, success=ok)

    assert await record("0", False) is None
    assert not await client.recall("ops", "queue")
    first = await record("1")
    assert first.metadata["status"] == "candidate"
    assert await record("1") == first
    with pytest.raises(ValueError, match="Conflicting"):
        await record("1", False)
    with pytest.raises(ValueError, match="new key"):
        await record("2", steps="Restart the database")
    with pytest.raises(ValueError, match="boolean"):
        await record("2", 1)
    assert (await record("2", False)).metadata["status"] == "candidate"
    verified = await record("3")
    assert verified.id == first.id
    assert verified.metadata == {
        "status": "established",
        "attempts": {"1": True, "2": False, "3": True},
    }
    verified.metadata["attempts"].clear()
    assert (await record("4", False)).metadata["status"] == "established"
    await client.remember("procedural", "ops", "Queue guidance", metadata=verified.metadata)
    hits = await client.recall("ops", "queue")
    assert {hit.content: hit.outcome for hit in hits} == {
        STEPS: ProcedureOutcome("established", attempts=4, successes=2),
        "Queue guidance": None,
    }
    assert await client.get("other", first.id) is None
    await client.purge_namespace("ops")
    assert await client.get("ops", first.id) is None
    assert (await record("1")).metadata["status"] == "candidate"


async def test_purge_while_embedding_blocks_late_outcome(store):
    async def embed(texts):
        await store.purge_namespace("ops")
        return [[1.0]]

    vectors = AsyncMock()
    vectors.embed.side_effect = embed
    client = Memory(vectors, store)
    with pytest.raises(ConcurrentWriteError):
        await client.record_outcome("ops", "queue", STEPS, attempt_id="1", success=True)
    assert await client.get("ops", "outcome:queue") is None


async def test_conversation_edits_cannot_reassign_evidence(tmp_path):
    async with SQLiteBackend(tmp_path / "agent.db") as db:
        vectors = AsyncMock()
        vectors.embed.return_value = [[1.0]]
        event = await Memory(vectors, db).record_outcome(
            "ops", "queue", STEPS, attempt_id="1", success=True
        )
        assert event is not None
        with pytest.raises(ValueError, match="new key"):
            await AgentMemory(db, vectors, AsyncMock()).update(event.id, "Other steps", "ops")
        assert await db.get_memory_by_id("ops", event.id) == event


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"attempts": ["a"], "status": "candidate"},
        {"attempts": {"a": 1}, "status": "candidate"},
        {"attempts": {" ": True}, "status": "candidate"},
        {"attempts": {"a": False}, "status": "candidate"},
        {"attempts": {"a": True}, "status": "established"},
        {"attempts": {"a": True, "b": True}, "status": "candidate"},
    ],
)
async def test_imported_records_cannot_claim_inconsistent_outcomes(store, metadata):
    scope = Memory(db=store).scope("ops")
    record = Record("outcome:queue", STEPS, None, metadata, "procedural", "ops")
    await store.upsert(record)
    (hit,) = await scope.recall("queue")
    assert hit.outcome is None
    with pytest.raises(ValueError, match="evidence"):
        await scope.record_outcome("queue", STEPS, attempt_id="new", success=True)
    assert await scope.get(record.id) == record
