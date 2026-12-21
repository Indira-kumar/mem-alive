"""Agent-memory lifecycle eval; scripted mode measures orchestration, not model quality.

Run ``python -m evals.agent_memory`` for deterministic correctness, or add
``--live --model MODEL --embedding-model MODEL`` for actual Ollama quality.
Live failures never fall back to scripted inference. Each run uses a fresh DB.
"""

import argparse
import asyncio
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import httpx
from mem_alive.backend.sqlite_backend import SQLiteBackend
from mem_alive.core.agent_memory import AgentMemory
from mem_alive.embedding.embedding_provider import EmbeddingProvider
from mem_alive.embedding.local_embedding_provider import LocalEmbeddingProvider
from mem_alive.inference import JSONInferenceProvider
from mem_alive.runtime import DEFAULT_MODEL

INITIAL = "The billing service uses SQLite as its primary database."
COMPATIBLE = "The billing service uses Redis for its job queue."
CORRECTION = (
    "Correction: the billing service now uses PostgreSQL instead of SQLite as its primary database."
)
CURRENT = "The billing service uses PostgreSQL as its primary database."
UNRELATED = "What is the national flower of Japan?"


class FixedEmbedding(EmbeddingProvider):
    """Identical vectors ensure similarity alone cannot erase compatible facts."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0, 1.0] if text == UNRELATED else [1.0, 0.0] for text in texts]


class ScriptedInference:
    """An explicit fixture policy: validates orchestration only, never model quality."""

    async def extract(self, messages, *, context=None):
        if messages[0]["content"] == "I moved to Lima last week.":
            return ["I live in Lima."]
        return [CURRENT if m["content"] == CORRECTION else m["content"] for m in messages]

    async def extract_entities(self, texts):
        return [
            [
                name
                for name in ("billing", "SQLite", "PostgreSQL", "Redis", "MySQL")
                if name.lower() in text.lower()
            ]
            for text in texts
        ]

    async def summarize(self, previous_summary, messages):
        return (previous_summary + " " + " ".join(m["content"] for m in messages)).strip()


async def evaluate(memory: AgentMemory) -> dict[str, bool]:
    """Score independently observable state, event identity, and scoped retrieval."""

    async def add(text, namespace="billing"):
        return await memory.add([{"role": "user", "content": text}], namespace)

    results = {}
    await add(INITIAL)
    initial_records = await memory.list("billing")
    initial_id = next((r["id"] for r in initial_records if r["content"] == INITIAL), None)
    await add(COMPATIBLE)
    records = await memory.list("billing")
    results["compatible-facts"] = len(records) == 2 and {
        r["content"] for r in records if not r["superseded"]
    } == {INITIAL, COMPATIBLE}
    events = await add(CORRECTION)
    records = await memory.list("billing")
    current = [r for r in records if r["content"] == CURRENT and not r["superseded"]]
    current_id = current[0]["id"] if len(current) == 1 else None
    results["correction-preserves-history"] = (
        len(records) == 3
        and current_id is not None
        and current_id != initial_id
        and any(e["event"] == "ADD" and e["memory"]["id"] == current_id for e in events)
        and any(
            r["id"] == initial_id and r["content"] == INITIAL and r["superseded"] for r in records
        )
        and any(r["content"] == COMPATIBLE and not r["superseded"] for r in records)
    )
    events = await add(CURRENT)
    results["duplicate-noop"] = (
        len(events) == 1
        and events[0]["event"] == "NONE"
        and events[0]["memory"]["id"] == current_id
        and await memory.list("billing") == records
    )
    await add("The payroll service uses MySQL as its database.", "payroll")
    foreign = await memory.list("payroll")
    hits = await memory.search("Which database does the billing service use?", "billing")
    results["namespace-isolation"] = (
        bool(foreign) and bool(hits) and all(r["namespace"] == "billing" for r in hits)
    )
    results["current-answer"] = (
        bool(hits) and hits[0]["id"] == current_id and all(h["id"] != initial_id for h in hits)
    )
    results["abstention"] = not await memory.search(UNRELATED, "billing", threshold=0.3)

    await add("The studio opens on Tuesday.", "studio")
    await add("The studio now opens on Thursday instead of Tuesday.", "studio")
    days = await memory.search("What day does the studio open?", "studio")
    results["schedule-change"] = [hit["content"] for hit in days] == [
        "The studio opens on Thursday."
    ] and {(r["content"], r["superseded"]) for r in await memory.list("studio")} == {
        ("The studio opens on Tuesday.", True),
        ("The studio opens on Thursday.", False),
    }
    for scope, turns, query, current_text in [
        (
            "home",
            ["We live in Rome.", "We work in Rome.", "We now live in Lima instead of Rome."],
            "Where do we live?",
            "We live in Lima.",
        ),
        (
            "move",
            ["I live in Rome.", "I moved to Lima last week."],
            "Where do I live?",
            "I live in Lima.",
        ),
        (
            "switch",
            [
                "The production database is MySQL.",
                "We switched the production database from MySQL to PostgreSQL.",
            ],
            "What is the production database?",
            "The production database is PostgreSQL.",
        ),
    ]:
        for turn in turns:
            await add(turn, scope)
        rows = await memory.list(scope)
        hits = await memory.search(query, scope)
        active = {current_text, *turns[1:-1]}
        results[f"{scope}-correction"] = (
            len(rows) == len(turns)
            and {r["content"] for r in rows if not r["superseded"]} == active
            and [r["content"] for r in rows if r["superseded"]] == [turns[0]]
            and bool(hits)
            and hits[0]["content"] == current_text
            and all(h["content"] in active for h in hits)
        )
    work = await memory.search("Where do we work?", "home")
    results["workplace-preserved"] = bool(work) and work[0]["content"] == "We work in Rome."
    await add("I moved to Slack.", "move")
    results["platform-not-home"] = {
        row["content"] for row in await memory.list("move") if not row["superseded"]
    } == {"I live in Lima.", "I moved to Slack."}
    return results


async def run(
    *,
    live=False,
    model=DEFAULT_MODEL,
    embedding_model="embeddinggemma",
    base_url="http://localhost:11434",
) -> dict:
    """Return evidence with explicit mode and settings; provider failures propagate."""
    with tempfile.TemporaryDirectory(prefix="mem-alive-eval-") as directory:
        path = Path(directory) / "memory.sqlite3"
        embeddings = LocalEmbeddingProvider(base_url, embedding_model) if live else FixedEmbedding()
        inference = JSONInferenceProvider(model, base_url=base_url) if live else ScriptedInference()
        async with AgentMemory(SQLiteBackend(path), embeddings, inference) as memory:
            results = await evaluate(memory)
            before = await memory.list("billing")
            summary_before = await memory.db.get_summary("billing")
            messages_before = await memory.db.recent_messages("billing")
        async with SQLiteBackend(path) as reopened:
            after = await reopened.list_memories("billing")
            results["context-durability"] = (
                bool(summary_before)
                and bool(messages_before)
                and await reopened.get_summary("billing") == summary_before
                and await reopened.recent_messages("billing") == messages_before
            )
            results["restart-durability"] = {
                r["id"]: (r["content"], r["superseded"]) for r in before
            } == {r.id: (r.content, r.superseded) for r in after} and len(after) == 3
    return {
        "mode": "live-model-quality" if live else "scripted-orchestration-only",
        "model": model if live else None,
        "embedding_model": embedding_model if live else None,
        "temperature": 0 if live else None,
        "think": False if live else None,
        "abstention_threshold": 0.3,
        "date": datetime.now(timezone.utc).isoformat(),
        "results": results,
        "passed": all(results.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--embedding-model", default="embeddinggemma")
    parser.add_argument("--base-url", default="http://localhost:11434")
    args = parser.parse_args()
    settings = {
        "mode": "live-model-quality" if args.live else "scripted-orchestration-only",
        "model": args.model if args.live else None,
        "embedding_model": args.embedding_model if args.live else None,
        "date": datetime.now(timezone.utc).isoformat(),
    }
    try:
        report = asyncio.run(run(**vars(args)))
    except httpx.HTTPError as exc:
        print(
            json.dumps(
                {**settings, "passed": False, "failure": "environment", "error": type(exc).__name__}
            )
        )
        raise SystemExit(2) from None
    except ValueError as exc:
        print(
            json.dumps(
                {**settings, "passed": False, "failure": "invalid-model-output", "error": str(exc)}
            )
        )
        raise SystemExit(1) from None
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
