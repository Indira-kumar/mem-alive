"""Exercise the public client with offline media and optional live retrieval."""

import argparse
import asyncio
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from mem_alive import LocalEmbeddingProvider, Memory, Source, SQLiteBackend


async def exercise(path: Path, embeddings: LocalEmbeddingProvider | None) -> dict[str, bool]:
    """Check independent writes and exact outcomes across two application sessions."""

    async def caption(image: Source) -> str:
        if image.data != b"fixture:platform":
            raise ValueError("Unexpected image")
        return "The last train departed from platform seven."

    async with SQLiteBackend(path) as db:
        memory = Memory(embeddings, db, extractors={"image/png": caption})
        old = await memory.remember("semantic", "lee", "Prefer aisle seats", key="seat")
        choice = await memory.remember(
            "semantic", "lee", Source("I prefer a window seat.", uri="chat://lee/1"), key="seat"
        )
        await memory.remember("semantic", "sam", "Prefer a window seat", key="seat")
        for _ in range(2):
            event = await memory.remember(
                "episodic",
                "lee",
                Source(b"fixture:platform", "image/png", "camera://2"),
                key="journey-2",
            )
        procedure = await memory.remember(
            "procedural",
            "lee",
            Source(
                {"refund": "Cancel the booking before requesting reimbursement."},
                "application/json",
                "tool://policy/8",
            ),
            metadata={"region": "EU"},
        )

    async with SQLiteBackend(path) as db:
        memory = Memory(embeddings, db)
        checks = {}
        records = [await memory.get("lee", key) for key in (choice, event, procedure)]
        checks["provenance"] = [(r.source, r.media_type) for r in records if r] == [
            ("chat://lee/1", "text/plain"),
            ("camera://2", "image/png"),
            ("tool://policy/8", "application/json"),
        ]
        checks["replacement"] = (
            old == choice
            and records[0] is not None
            and (records[0].content == "I prefer a window seat.")
        )
        queries = [
            ("semantic", "window seat", "Where do I like to sit on a flight?", choice),
            (
                "episodic",
                "train platform",
                "Which platform did my previous train leave from?",
                event,
            ),
            (
                "procedural",
                "booking refund",
                "How do I get my money back for a reservation?",
                procedure,
            ),
        ]
        for kind, literal, paraphrase, expected in queries:
            hits = await memory.recall("lee", paraphrase if embeddings else literal, top_k=1)
            checks[kind] = [(h.namespace, h.id) for h in hits] == [("lee", expected)]
        hits = await memory.recall("lee", "train platform", memory_type="episodic")
        checks["single-event"] = [h.id for h in hits] == [event]
        checks["filtered"] = not await memory.recall("lee", "booking refund", {"region": "US"})
        checks["abstain"] = not await memory.recall("lee", "How do jellyfish reproduce?")
        await memory.forget("lee", choice)
        checks["scoped-forget"] = (
            await memory.get("lee", choice) is None
            and await memory.get("sam", choice) is not None
            and not await memory.recall("lee", "window seat", memory_type="semantic")
        )
        if embeddings is None:
            await memory.remember("semantic", "lee", "My favorite color is green.")
            checks["question-words"] = not await memory.recall("lee", "What is my address?")
            file = path.with_name("manual.txt")
            file.write_text(
                "Deposit the customs forms in the blue box at the main gate beside the entrance, "
                "then collect the baggage receipt from the clerk before leaving the building.",
                encoding="utf-8",
            )
            manual = await memory.remember("procedural", "lee", await Source.from_file(file))
            checks["long-note"] = [h.id for h in await memory.recall("lee", "customs")] == [manual]
            steps = "Restart a stalled worker and verify the queue drains."
            first = await memory.record_outcome(
                "ops", "worker", steps, attempt_id="1", success=True
            )
            replay = await memory.record_outcome(
                "ops", "worker", steps, attempt_id="1", success=True
            )
            checks["procedure-candidate"] = (
                first is not None
                and first == replay
                and first.metadata["status"] == "candidate"
                and not await memory.recall("ops", "worker", {"status": "established"})
            )

    if embeddings is None:
        async with SQLiteBackend(path) as reopened:
            memory = Memory(db=reopened)
            await memory.record_outcome("ops", "worker", steps, attempt_id="2", success=True)
            await memory.record_outcome("ops", "worker", steps, attempt_id="3", success=False)
            hits = await memory.recall("ops", "queue", {"status": "established"})
            checks["procedure-evidence"] = (
                len(hits) == 1
                and hits[0].content == steps
                and hits[0].metadata["attempts"] == {"1": True, "2": True, "3": False}
            )
    return checks


async def run(live: bool = False) -> dict[str, bool]:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "travel.sqlite3"
        if live:
            async with LocalEmbeddingProvider() as embeddings:
                return await exercise(path, embeddings)
        return await exercise(path, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use embeddinggemma via local Ollama")
    live = parser.parse_args().live
    results = asyncio.run(run(live))
    print(
        json.dumps(
            {
                "date": datetime.now(UTC).isoformat(),
                "model": "embeddinggemma" if live else "lexical",
                "threshold": 0.3,
                "results": results,
            },
            indent=2,
        )
    )
    raise SystemExit(0 if all(results.values()) else 1)
