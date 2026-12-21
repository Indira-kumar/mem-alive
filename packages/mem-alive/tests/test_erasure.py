"""A namespace purge is a barrier for writes and future extraction context."""

import sqlite3
from unittest.mock import AsyncMock, Mock

import pytest
from mem_alive import AgentMemory, InMemoryBackend, Memory, SQLiteBackend, StorageBackend
from mem_alive.backend.sqlite_backend import ConcurrentWriteError


@pytest.fixture(params=["ram", "sqlite"])
async def store(request, tmp_path):
    if request.param == "ram":
        yield InMemoryBackend()
    else:
        async with SQLiteBackend(tmp_path / "test.db") as db:
            yield db


async def test_exact_scope_reusable_after_purge(store):
    memory = Memory(db=store)
    for ns in ("user", " user "):
        record = await memory.remember("semantic", ns, "tea", key="drink")
    with pytest.raises(ValueError):
        await memory.purge_namespace("   ")
    await memory.purge_namespace("user")
    await memory.purge_namespace("user")
    assert not await memory.recall("user", "tea")
    assert await memory.get("user", record) is None
    assert await memory.get(" user ", record) is not None
    await memory.remember("semantic", "user", "coffee", key="drink")
    replacement = await memory.get("user", record)
    assert replacement is not None and replacement.content == "coffee"


async def test_unsupported_store_does_not_fake_erasure():
    store = Mock(spec=StorageBackend)
    with pytest.raises(NotImplementedError):
        await Memory(db=store).purge_namespace("user")
    store.delete.assert_not_called()


async def test_pending_extraction_cannot_repopulate_purged_namespace(store):
    host = Memory(db=store)

    async def extract(source):
        await host.purge_namespace("user")
        await host.remember("semantic", "user", "new", key="slot")
        return source.data

    pending = Memory(db=store, extractors={"text/plain": extract})
    with pytest.raises(ConcurrentWriteError):
        await pending.remember("semantic", "user", "stale", key="slot")
    assert not await host.recall("user", "stale")
    assert await host.recall("user", "new")
    await pending.remember("semantic", "other", "safe", key="slot")
    assert await host.recall("other", "safe")


async def test_conversation_queued_before_purge_cannot_restore_an_erased_turn(tmp_path):
    async with SQLiteBackend(tmp_path / "agent.db") as db:
        vectors = AsyncMock()
        vectors.embed.return_value = [[1.0]]
        agent = AgentMemory(db, vectors, AsyncMock())
        revision = db.revision

        async def after_waiting(namespace):
            # A second client erased the scope while this turn waited for its write lock.
            await db.purge_namespace(namespace)
            return await revision(namespace)

        db.revision = AsyncMock(side_effect=after_waiting)
        with pytest.raises(ConcurrentWriteError):
            await agent.add([{"role": "user", "content": "old"}], "user", infer=False)
        assert not await db.recent_messages("user")
        assert not await agent.list("user")


async def test_erased_content_is_absent_from_next_extraction(tmp_path):
    db = SQLiteBackend(tmp_path / "agent.db")
    vectors = AsyncMock()
    vectors.embed.return_value = [[1.0]]
    inference = AsyncMock()
    inference.extract.return_value = ["secret"]
    inference.summarize.return_value = "secret"
    inference.extract_entities.return_value = [["secret"]]
    async with AgentMemory(db, vectors, inference) as agent:
        (event,) = await agent.add([{"role": "user", "content": "secret"}], "user")
        identifier = event["memory"]["id"]
        await agent.delete(identifier, "user")
        assert await agent.history(identifier, "user")
        await agent.add([{"role": "user", "content": "raw secret"}], "user", infer=False)
        await agent.add([{"role": "user", "content": "secret"}], "user")
        await agent.purge_namespace("user")
        with sqlite3.connect(tmp_path / "agent.db") as check:
            # Search alone cannot reveal orphaned entities or namespace identifiers.
            for table in ("memories", "history", "entities", "context", "messages", "revisions"):
                assert not check.execute(f"SELECT * FROM {table}").fetchall()
        assert not await agent.history(identifier, "user")
        inference.extract.return_value = []
        inference.summarize.return_value = ""
        messages = [{"role": "user", "content": "new session"}]
        await agent.add(messages, "user")
        context = inference.extract.await_args.kwargs["context"]
        assert context["summary"] == ""
        assert context["recent_messages"] == []
        assert context["recent_memories"] == context["relevant_memories"] == []
        inference.summarize.assert_awaited_with("", messages)


async def test_purge_rejects_stale_context_after_reuse(tmp_path):
    path = tmp_path / "memory.db"
    async with SQLiteBackend(path) as a, SQLiteBackend(path) as b:
        await a.apply_changes([], [], context_namespace="x", summary="secret")
        revision = await a.revision("x")
        await b.purge_namespace("x")
        await b.apply_changes([], [], context_namespace="x", summary="clean")
        with pytest.raises(ConcurrentWriteError):
            await a.apply_changes(
                [], [], namespace_revision=("x", revision), context_namespace="x", summary="secret"
            )
        assert await a.get_summary("x") == "clean"


async def test_purge_rolls_back_every_table_on_failure(tmp_path):
    path = tmp_path / "memory.db"
    async with SQLiteBackend(path) as db:
        record = await Memory(db=db).remember("semantic", "user", "tea")
        revision = await db.revision("user")
        with sqlite3.connect(path) as control:
            control.execute(
                "CREATE TRIGGER fail BEFORE DELETE ON history "
                "BEGIN SELECT RAISE(ABORT, 'purge failed'); END"
            )
        with pytest.raises(sqlite3.IntegrityError):
            await db.purge_namespace("user")
        assert await db.get_memory_by_id("user", record)
        assert await db.history("user", record)
        assert await db.revision("user") == revision
