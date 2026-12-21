"""Measure portable recall on the retrieval corpus using the public client."""

import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from time import perf_counter

from mem_alive import EmbeddingProvider, LocalEmbeddingProvider, Memory, SQLiteBackend
from mem_alive.inference import JSONInferenceProvider

from .retrieval import load_cases, score, summarize


def _scope(item: dict) -> str:
    return json.dumps([item.get("user"), item.get("project")])


async def exercise(
    cases: list[dict],
    embeddings: EmbeddingProvider | None = None,
    judge: JSONInferenceProvider | None = None,
) -> list[dict]:
    """Use only the supplied records and request. Gold labels stay in the scorer."""
    runs = []
    for case in cases:
        async with SQLiteBackend(":memory:") as db:
            memory = Memory(embeddings, db)
            ids = {}
            for item in case["memories"]:
                mid = await memory.remember(
                    item["type"],
                    _scope(item),
                    item["text"],
                    occurred_at=datetime.now(UTC) - timedelta(days=item.get("age_days", 0)),
                )
                ids[mid] = item["id"]
                if item.get("state") == "superseded":
                    await memory.forget(_scope(item), mid)

            request = case["request"]
            start = perf_counter()
            hits = await memory.recall(
                _scope(request),
                request["query"],
                relevance_filter=judge.relevance_filter if judge else None,
            )
            runs.append(
                {
                    "case_id": case["id"],
                    "latency_ms": (perf_counter() - start) * 1000,
                    "hit_ids": [ids[h.id] for h in hits],
                    "context_tokens": sum(len(h.content.split()) for h in hits),
                }
            )
    return runs


async def run(mode: str) -> dict:
    cases = load_cases()
    async with AsyncExitStack() as stack:
        embeddings = judge = None
        if mode != "lexical":
            embeddings = await stack.enter_async_context(LocalEmbeddingProvider())
        if mode == "filtered":
            judge = await stack.enter_async_context(JSONInferenceProvider("qwen3:4b"))
        runs = await exercise(cases, embeddings, judge)
    scores = score(cases, runs)
    return {
        "date": datetime.now(UTC).isoformat(),
        "mode": mode,
        "embedding_model": embeddings.model if embeddings else None,
        "filter_model": "qwen3:4b" if judge else None,
        "context_token_unit": "whitespace-separated words",
        "runs": runs,
        "scores": [asdict(item) for item in scores],
        "summary": summarize(scores),
        "passed": sum(item.passed for item in scores),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["lexical", "vector", "filtered"], default="lexical")
    report = asyncio.run(run(parser.parse_args().mode))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] == len(report["runs"]) else 1)
