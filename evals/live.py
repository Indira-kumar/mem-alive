"""Repeat both local Ollama evals, retaining every trial and failing on any miss."""

import argparse
import asyncio
import json
from datetime import UTC, datetime

import httpx
from mem_alive.runtime import DEFAULT_MODEL

from . import agent_memory, portable


async def run(models: list[str], trials: int) -> bool:
    if trials < 1 or not models:
        raise ValueError("Provide at least one trial and inference model")
    passed = True
    # Run each model separately so machines with limited VRAM need only one at a time.
    for model in [None, *models]:
        for trial in range(1, trials + 1):
            if model is None:
                checks = await portable.run(live=True)
                report = {
                    "date": datetime.now(UTC).isoformat(),
                    "embedding_model": "embeddinggemma",
                    "results": checks,
                    "passed": bool(checks) and all(checks.values()),
                }
            else:
                report = await agent_memory.run(live=True, model=model)
            print(json.dumps({"trial": trial, **report}), flush=True)
            passed = passed and report["passed"] is True
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=[DEFAULT_MODEL])
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    try:
        passed = asyncio.run(run(args.models, args.trials))
    except httpx.HTTPError as exc:
        print(json.dumps({"failure": "environment", "error": type(exc).__name__}))
        raise SystemExit(2) from None
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
