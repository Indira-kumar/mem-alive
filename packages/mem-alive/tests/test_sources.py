import pytest
from mem_alive import Memory, Source, SQLiteBackend


async def test_different_media_share_one_searchable_index(tmp_path):
    notes = tmp_path / "résumé.md"
    notes.write_text("Ana prefers a quiet room", encoding="utf-8")
    path = tmp_path / "concierge.sqlite3"

    async def transcribe(source: Source) -> str:
        assert source.data == b"voice note"
        return "Ana booked a quiet room"

    async with SQLiteBackend(path) as db:
        memory = Memory(db=db, extractors={"audio/wav": transcribe})
        await memory.remember("semantic", "ana", await Source.from_file(notes))
        await memory.remember(
            "episodic", "ana", Source(b"voice note", "audio/wav", uri="chat://ana/7")
        )
        await memory.remember(
            "procedural",
            "ana",
            Source({"instruction": "request quiet floor"}, "application/json", uri="tool://9"),
        )

    async with SQLiteBackend(path) as db:
        memory = Memory(db=db)
        hits = await memory.recall("ana", "quiet")
        assert {(hit.source, hit.media_type, hit.content) for hit in hits} == {
            (notes.as_uri(), "text/markdown", "Ana prefers a quiet room"),
            ("chat://ana/7", "audio/wav", "Ana booked a quiet room"),
            ("tool://9", "application/json", '{"instruction":"request quiet floor"}'),
        }


async def test_binary_query_uses_registered_extractor_and_preserves_origin():
    async def read_scan(source: Source) -> str:
        assert source.uri == "object://inbox/scan"
        return "credit limit"

    memory = Memory(extractors={"image/png": read_scan})
    await memory.remember("semantic", "accounts", "credit limit increased")
    image = Source(b"scan", "image/png", uri="object://inbox/scan")
    (result,) = await memory.recall("accounts", image)
    assert result.content == "credit limit increased"
    assert result.source is None


@pytest.mark.parametrize(
    "source",
    [
        Source(b"raw", "image/jpeg"),
        Source(b"\xff", "text/plain"),
        Source(b"{broken", "application/json"),
        Source({"value": float("inf")}, "application/json"),
        Source(" ", "text/plain"),
    ],
)
async def test_bad_input_does_not_replace_existing_record(source):
    memory = Memory()
    key = await memory.remember("semantic", "chat", "original", key="fact")
    with pytest.raises(ValueError):
        await memory.remember("semantic", "chat", source, key="fact")
    stored = await memory.get("chat", key)
    assert stored is not None and stored.content == "original"
