import pytest
from mem_alive import LanceDBBackend, Memory, Record, Source

pytest.importorskip("lancedb")


class Vectors:
    async def embed(self, texts):
        return [[1.0, 0.0] if text == "near" else [0.8, 0.6] for text in texts]


async def test_scope_and_exact_filters_apply_before_candidate_budget(tmp_path):
    scope = "shop's notes"
    attrs = {"region": "Côte d'Ivoire", "flags": [True, {"n": None}]}
    async with LanceDBBackend(tmp_path, dimension=2) as db:
        await db.upsert_many(
            [
                Record(
                    str(i), "near", [1, 0], {**attrs, "flags": [1, {"n": None}]}, "semantic", scope
                )
                for i in range(80)
            ]
        )
        client = Memory(Vectors(), db)
        await client.remember("episodic", scope, "near", attrs)
        await client.remember("semantic", "another", "near", attrs, key="item")
        await db.upsert(Record("old", "near", [1, 0], attrs, "semantic", scope, superseded=True))
        await db.create_index()
        source = Source("answer", uri="tool://1")
        mid = await client.remember("semantic", scope, source, attrs, key="item")
        (hit,) = await client.recall(scope, "near", attrs, top_k=1, memory_type="semantic")
        assert hit.id == mid and hit.source == source.uri
        assert not await client.recall(scope, "near", {"missing": None})
        hit.metadata.clear()
        row = await client.get(scope, mid)
        assert row is not None and row.metadata == attrs

    async with LanceDBBackend(tmp_path, dimension=2) as db:
        client = Memory(Vectors(), db)
        row = await client.get(scope, mid)
        assert row is not None and row.content == "answer"
        await client.remember("semantic", scope, "update", key="item")
        row = await client.get(scope, mid)
        assert row is not None and row.content == "update"
        assert (await client.recall(scope, "update", top_k=1))[0].content == "update"
        await client.forget(scope, mid)
        assert all(hit.id != mid for hit in await client.recall(scope, "update"))
        assert await client.get(scope, mid) is None
        row = await client.get("another", mid)
        assert row is not None and row.content == "near"

    with pytest.raises(ValueError, match="schema"):
        async with LanceDBBackend(tmp_path, dimension=3):
            pytest.fail("Opened with incompatible embedding dimensions")


async def test_reject_invalid_embeddings_and_duplicate_batch(tmp_path):
    async with LanceDBBackend(tmp_path, dimension=2) as db:
        row = Record("1", "near", [1], {}, "semantic", "s")
        with pytest.raises(ValueError, match="dimension"):
            await db.upsert(row)
        with pytest.raises(ValueError, match="dimension"):
            await Memory(db=db).recall("s", "near")
        with pytest.raises(ValueError, match="Duplicate"):
            await db.upsert_many([row, row])
        assert await db.get_memory_by_id("s", "1") is None
