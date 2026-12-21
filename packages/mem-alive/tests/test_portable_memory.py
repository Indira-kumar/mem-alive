from datetime import UTC, datetime, timedelta

import pytest
from mem_alive import InMemoryBackend, Memory, SQLiteBackend


@pytest.fixture(params=["ram", "sqlite"])
async def storage(request, tmp_path):
    if request.param == "ram":
        yield InMemoryBackend()
    else:
        async with SQLiteBackend(tmp_path / "test.sqlite3") as db:
            yield db


async def test_one_global_budget_and_explicit_corrections(storage):
    memory = Memory(db=storage)
    old = await memory.remember("semantic", "shop", "Billing uses SQLite", key="primary")
    await memory.remember("semantic", "shop", "Billing uses Redis for jobs")
    current = await memory.remember("semantic", "shop", "Billing uses PostgreSQL", key="primary")
    await memory.remember("episodic", "shop", "Billing migration succeeded")
    await memory.remember("procedural", "shop", "Back up billing before migration")

    assert old == current
    hits = await memory.recall("shop", "billing", top_k=10)
    assert {hit.content for hit in hits} == {
        "Billing uses PostgreSQL",
        "Billing uses Redis for jobs",
        "Billing migration succeeded",
        "Back up billing before migration",
    }
    (best,) = await memory.recall("shop", "billing migration succeeded", top_k=1)
    assert best.memory_type == "episodic"
    assert best.score == 1
    assert await memory.recall("shop", "phone number") == []


async def test_scoped_replay_survives_restart(tmp_path):
    path = tmp_path / "memories.sqlite3"
    async with SQLiteBackend(path) as db:
        memory = Memory(db=db)
        for scope in ("east", "west"):
            for _ in range(2):
                record_id = await memory.remember("episodic", scope, f"Flight {scope}", key="42")

    async with SQLiteBackend(path) as reopened:
        memory = Memory(db=reopened)
        (hit,) = await memory.recall("east", "flight")
        assert hit.content == "Flight east"
        assert hit.id == record_id
        await memory.forget("east", hit.id)
        assert await memory.get("east", hit.id) is None
        assert await memory.recall("east", "flight") == []
        other = await memory.get("west", hit.id)
        assert other is not None and other.content == "Flight west"


async def test_scoped_vector_recall_and_type_specific_ties(storage):
    class ConstantVectors:
        async def embed(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    memory = Memory(ConstantVectors(), storage)
    for i in range(110):
        await memory.remember("semantic", "ops", f"Restart service {i}")
    early = datetime.now(UTC) - timedelta(days=31)
    await memory.remember("procedural", "ops", "restart docker", occurred_at=early)
    await memory.remember("procedural", "ops", "update nginx")
    (best,) = await memory.recall("ops", "restart docker", memory_type="procedural", top_k=1)
    assert best.content == "restart docker"
    old = await memory.remember("episodic", "ops", "crash", occurred_at=early)
    new = await memory.remember("episodic", "ops", "crash")
    episodes = await memory.recall("ops", "crash", memory_type="episodic")
    assert [hit.id for hit in episodes] == [new, old]


async def test_metadata_filters_are_exact_and_snapshots_are_detached(storage):
    memory = Memory(db=storage)
    private = {"tenant": 1, "flags": ["internal"]}
    record_id = await memory.remember("semantic", "ops", "Use UTC", private)
    private["flags"].clear()
    assert await memory.recall("ops", "UTC", {"missing": None}) == []
    assert await memory.recall("ops", "UTC", {"tenant": True}) == []
    (hit,) = await memory.recall("ops", "UTC", {"flags": ["internal"]})
    hit.metadata["flags"].clear()
    snapshot = await memory.get("ops", record_id)
    assert snapshot is not None and snapshot.metadata["flags"] == ["internal"]


@pytest.mark.parametrize("invalid", [[], [[]], [[0]], [[False]], [[float("inf")]], [[1], [2]]])
async def test_failed_embedding_cannot_replace_good_data(storage, invalid):
    class Provider:
        vectors = [[1.0]]

        async def embed(self, texts):
            return self.vectors

    provider = Provider()
    memory = Memory(provider, storage)
    record_id = await memory.remember("semantic", "ops", "original", key="k")
    provider.vectors = invalid
    with pytest.raises(ValueError, match="embedding"):
        await memory.remember("semantic", "ops", "replacement", key="k")
    snapshot = await memory.get("ops", record_id)
    assert snapshot is not None and snapshot.content == "original"


async def test_dimension_change_fails_on_write_and_read(storage):
    class Provider:
        async def embed(self, texts):
            return [[1, 2, 3]]

    await Memory(db=storage).remember("episodic", "ops", "update")
    memory = Memory(Provider(), storage)
    with pytest.raises(ValueError, match="dimension"):
        await memory.remember("episodic", "ops", "reboot")
    with pytest.raises(ValueError, match="dimension"):
        await memory.recall("ops", "update")


async def test_offline_search_ignores_question_words_and_finds_terms_in_long_notes():
    memory = Memory()
    await memory.remember("semantic", "lee", "My favorite color is green.")
    manual = await memory.remember(
        "procedural",
        "lee",
        "The dispatch manual says that the customs declaration forms must be deposited "
        "in the blue box at the main gate beside the entrance.",
    )
    assert await memory.recall("lee", "What is my address?") == []
    assert [h.id for h in await memory.recall("lee", "customs")] == [manual]


@pytest.mark.parametrize("top_k", [-1, True, 0.5])
async def test_invalid_limit_cannot_return_unbounded_context(top_k):
    with pytest.raises(ValueError, match="top_k"):
        await Memory().recall("ops", "incident", top_k=top_k)


@pytest.mark.parametrize("threshold", [-0.01, 1.01, False, float("nan")])
async def test_invalid_threshold_is_rejected(threshold):
    with pytest.raises(ValueError, match="threshold"):
        await Memory().recall("ops", "incident", threshold=threshold)


async def test_foreign_backend_cannot_leak_unscoped_hits():
    from mem_alive import Query, Record

    class ExternalStore:
        async def candidates(self, query: Query) -> list[Record]:
            return [
                Record("1", "private plans", None, {}, "semantic", "other"),
                Record("2", "expired plans", None, {}, "semantic", "me", superseded=True),
                Record("3", "public plans", None, {}, "semantic", "me"),
            ]

        async def get_memory_by_id(self, namespace: str, id: str) -> Record:
            return Record(id, "private plans", None, {}, "semantic", "other")

        async def upsert(self, memory: Record) -> None:
            raise NotImplementedError

        async def delete(self, namespace: str, id: str) -> None:
            raise NotImplementedError

    client = Memory(db=ExternalStore())
    assert [h.id for h in await client.recall("me", "plans")] == ["3"]
    assert await client.get("me", "1") is None
