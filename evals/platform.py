"""Apply the same public API to preferences, lesson history and fulfillment."""

import asyncio
import json
import tempfile
from pathlib import Path

from mem_alive import Memory, SQLiteBackend


async def evaluate(path: Path) -> dict[str, bool]:
    async with SQLiteBackend(path) as db:
        client = Memory(db=db)
        guest = client.scope("guest:42")
        await guest.remember("semantic", "Aisle seat", key="seat")
        await guest.remember("semantic", "Window seat", key="seat")
        student = client.scope("student:42")
        for lesson in ("Fractions introduced", "Fractions practiced"):
            await student.remember("episodic", lesson)
        await client.scope("store:42").remember(
            "procedural", "Wrap ceramics before packing", metadata={"fragile": True}
        )

    async with SQLiteBackend(path) as db:
        client = Memory(db=db)
        guest = client.scope("guest:42")
        seat = await guest.get_by_key("semantic", "seat")
        lessons = await client.scope("student:42").recall("fractions")
        store = client.scope("store:42")
        instructions = await store.recall("packing", metadata={"fragile": True})
        return {
            "current-preference": seat is not None and seat.content == "Window seat",
            "no-stale-value": not await guest.recall("aisle"),
            "distinct-lessons": sorted(h.content for h in lessons)
            == ["Fractions introduced", "Fractions practiced"],
            "packing-rule": [h.content for h in instructions] == ["Wrap ceramics before packing"],
            "inapplicable-rule": not await store.recall("packing", metadata={"fragile": False}),
            "isolated-search": not await guest.recall("packing fractions"),
            "isolated-lookup": await store.get_by_key("semantic", "seat") is None,
        }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        checks = asyncio.run(evaluate(Path(directory) / "memory.sqlite3"))
    print(json.dumps(checks, indent=2))
    raise SystemExit(0 if all(checks.values()) else 1)
