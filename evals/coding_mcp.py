"""Drive the installed coding product over stdio across independent server processes."""

import asyncio
import json
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mem_alive import Memory, SQLiteBackend
from mem_alive_coding import CodingMemory


@asynccontextmanager
async def session(
    path: Path, user: str, repo: str, *, read_only: bool = True
) -> AsyncIterator[ClientSession]:
    args = ["--db", str(path), "--user", user, "--repo", repo]
    if read_only:
        args.append("--read-only")
    server = StdioServerParameters(command="mem-alive-coding", args=args)
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        await client.initialize()
        yield client


async def call(client: ClientSession, tool: str, **kwargs) -> dict:
    response = await client.call_tool(tool, kwargs)
    if response.isError or response.structuredContent is None:
        raise RuntimeError(f"Unexpected {tool} response: {response.content}")
    return response.structuredContent


async def evaluate(path: Path) -> dict[str, bool]:
    async with SQLiteBackend(path) as db:
        coding = CodingMemory(Memory(db=db), user="lee", repository="shop")
        await coding.defaults.remember("semantic", "Run unit tests first", key="tests")
        for attempt in ("1", "2"):
            await coding.repository.record_outcome(
                "backfill", "Backfill before migration", attempt_id=attempt, success=True
            )
    checks = {}
    async with session(path, "lee", "shop", read_only=False) as client:
        await call(client, "save_decision", topic="tests", text="Use mocks")
        await call(client, "save_decision", topic="tests", text="Run integration tests first")
        await call(client, "record_episode", summary="Checkout callback timed out")
    async with session(path, "lee", "shop") as client:
        checks["read-only"] = {tool.name for tool in (await client.list_tools()).tools} == {
            "get_decision",
            "search_repository",
        }
        checks["override-after-restart"] = await call(client, "get_decision", topic="tests") == {
            "found": True,
            "text": "Run integration tests first",
            "scope": "repository",
        }
        checks["no-stale-decision"] = not (await call(client, "search_repository", query="mocks"))[
            "result"
        ]
        events = (await call(client, "search_repository", query="callback"))["result"]
        checks["episode"] = [(h["kind"], h["text"]) for h in events] == [
            ("episodic", "Checkout callback timed out")
        ]
        rules = (await call(client, "search_repository", query="backfill"))["result"]
        checks["host-evidence"] = [(r["status"], r["successes"]) for r in rules] == [
            ("established", 2)
        ]
        checks["abstain"] = not (await call(client, "search_repository", query="tls"))["result"]
    async with session(path, "lee", "books") as client:
        checks["user-default"] = await call(client, "get_decision", topic="tests") == {
            "found": True,
            "text": "Run unit tests first",
            "scope": "user",
        }
        checks["repository-isolation"] = not (
            await call(client, "search_repository", query="callback")
        )["result"]
    async with session(path, "sam", "shop") as client:
        checks["user-isolation"] = await call(client, "get_decision", topic="tests") == {
            "found": False
        }
    return checks


async def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        async with asyncio.timeout(60):
            checks = await evaluate(Path(directory) / "coding.sqlite3")
    print(json.dumps(checks, indent=2))
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    asyncio.run(main())
