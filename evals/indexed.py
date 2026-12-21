"""Compare scoped vector retrieval across storage engines on a seeded local corpus."""

import argparse
import asyncio
import json
import random
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

from mem_alive import LanceDBBackend, Memory, Record, SQLiteBackend, StorageBackend


class Vectors:
    def __init__(self, dimension: int):
        self.dimension = dimension

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [random.Random(text).choices(VALUES, k=self.dimension) for text in texts]


VALUES = [random.Random(i).uniform(-1, 1) for i in range(1000)]


async def measure(db: StorageBackend, vectors: Vectors, size: int) -> dict:
    client = Memory(vectors, db)
    times, matches = [], []
    for i in (0, 1, size // 3, size // 2, size - 2, size - 1):
        start = perf_counter()
        hits = await client.recall("a", f"Reference number {i}")
        times.append((perf_counter() - start) * 1000)
        matches.append(bool(hits) and hits[0].id == str(i))
    scoped = await client.recall(
        "a", f"Reference number {size - 1}", metadata={"last": True}, top_k=1
    )
    return {
        "median_ms": round(median(times[1:]), 2),
        "top_one": sum(matches),
        "filtered": [h.id for h in scoped] == [str(size - 1)],
    }


async def run(size: int = 512, dimension: int = 64) -> dict:
    if size < 64 or dimension < 8:
        raise ValueError("Use at least 64 records and 8 dimensions")
    vectors = Vectors(dimension)
    texts = [f"Reference number {i}" for i in range(size)]
    records = [
        Record(str(i), text, vector, {"last": i == size - 1}, "semantic", "a")
        for i, (text, vector) in enumerate(zip(texts, await vectors.embed(texts)))
    ]
    with tempfile.TemporaryDirectory() as tmp:
        async with SQLiteBackend(Path(tmp) / "exact.db") as db:
            await db.apply_changes(records, [])
            exact = await measure(db, vectors, size)
        async with LanceDBBackend(Path(tmp) / "index", dimension=dimension) as index:
            await index.upsert_many(records)
            await index.create_index()
            indexed = await measure(index, vectors, size)
    return {
        "records": size,
        "dimension": dimension,
        "sqlite": exact,
        "lancedb": indexed,
        "passed": all(r["top_one"] == 6 and r["filtered"] for r in (exact, indexed)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--dimension", type=int, default=64)
    report = asyncio.run(run(**vars(parser.parse_args())))
    print(json.dumps(report))
    raise SystemExit(0 if report["passed"] else 1)
