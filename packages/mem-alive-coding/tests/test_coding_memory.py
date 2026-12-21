from pathlib import Path

import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from mem_alive import Memory, SQLiteBackend
from mem_alive_coding import CodingMemory
from mem_alive_coding.server import create_server


@pytest.mark.parametrize("user,repo", [("", "x"), (" ", "x"), ("x", ""), ("x", "\t")])
def test_identity_must_be_explicit(user, repo):
    with pytest.raises(ValueError):
        CodingMemory(Memory(), user=user, repository=repo)


async def test_repository_overrides_share_only_explicit_defaults():
    memory = Memory()
    a = CodingMemory(memory, user="team:alice", repository="shop")
    b = CodingMemory(memory, user="team:alice", repository="store")
    c = CodingMemory(memory, user="team", repository="alice:shop")
    await a.defaults.remember("semantic", "unit first", key="tests")
    override = await a.repository.remember("semantic", "integration first", key="tests")
    local, general = await a.decision("tests"), await b.decision("tests")
    assert local and local.content == "integration first"
    assert general and general.content == "unit first"
    assert await c.decision("tests") is None
    assert await a.decision("test") is None
    assert await b.repository.recall("integration") == []
    await a.repository.forget(override)
    assert await a.decision("tests") == general


def session(path: Path, *, read_only: bool = False):
    server = create_server(path, user="lee", repository="app", read_only=read_only)
    return create_connected_server_and_client_session(server._mcp_server)


async def test_tools_cannot_select_identity_or_promote_procedures(tmp_path):
    path = tmp_path / "coding.sqlite3"
    async with session(path) as client:
        tools = (await client.list_tools()).tools
        assert {tool.name: set(tool.inputSchema["properties"]) for tool in tools} == {
            "get_decision": {"topic"},
            "search_repository": {"query", "limit"},
            "save_decision": {"topic", "text"},
            "record_episode": {"summary"},
        }
        # Even when a client supplies extra arguments, the SDK cannot change the scope.
        await client.call_tool(
            "save_decision", {"topic": "tests", "text": "secret", "repository": "other"}
        )
        for tool, args in [
            ("save_decision", {"topic": " ", "text": "anything"}),
            ("save_decision", {"topic": "tests", "text": " "}),
            ("record_episode", {"summary": "x" * 4097}),
            ("search_repository", {"query": "tests", "limit": 11}),
            ("search_repository", {"query": "tests", "limit": True}),
        ]:
            assert (await client.call_tool(tool, args)).isError
    async with SQLiteBackend(path) as db:
        other = CodingMemory(Memory(db=db), user="lee", repository="other")
        assert await other.decision("tests") is None


async def test_search_reports_host_evidence_without_leaking_raw_attempt_ids(tmp_path):
    path = tmp_path / "coding.sqlite3"
    async with SQLiteBackend(path) as db:
        coding = CodingMemory(Memory(db=db), user="lee", repository="app")
        await coding.repository.record_outcome(
            "queue", "Queue drained after restart", attempt_id="private-run", success=True
        )
        await coding.repository.remember(
            "procedural", "Queue inspection", metadata={"attempts": "unrelated"}
        )
    async with session(path, read_only=True) as client:
        reply = await client.call_tool("search_repository", {"query": "queue"})
        assert reply.structuredContent
        hits = {hit["text"]: hit for hit in reply.structuredContent["result"]}
        assert "status" not in hits["Queue inspection"]
        candidate = hits["Queue drained after restart"]
        assert candidate["status"] == "candidate"
        assert candidate["attempts"] == candidate["successes"] == 1
        assert "private-run" not in str(reply)


def test_surrogate_pairs_cannot_alias_unicode_ids():
    memory = Memory()
    CodingMemory(memory, user="🦉", repository="🦉")
    for key in ("user", "repository"):
        ids = {"user": "🦉", "repository": "🦉", key: "\ud83e\udd89"}
        with pytest.raises(ValueError):
            CodingMemory(memory, user=ids["user"], repository=ids["repository"])
