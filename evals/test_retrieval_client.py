"""Exercise filtering at the public recall boundary without running a model."""

import json
from unittest.mock import AsyncMock

import httpx
import pytest
from mem_alive import Memory
from mem_alive.inference import JSONInferenceProvider

from evals.retrieval import score
from evals.retrieval_client import exercise


async def test_filtered_retrieval_keeps_only_cited_scoped_memories():
    def respond(request):
        body = json.loads(request.content)
        data = json.loads(body["messages"][1]["content"])
        assert data == {
            "texts": {"1": "Parcel shipment", "2": "Parcel collection at Depot 7"},
            "query": "parcel",
        }
        return httpx.Response(
            200,
            json={
                "done": True,
                "message": {"content": '{"answer":"Generated content","sources":[2]}'},
            },
        )

    def parcel(identifier, text, project="a", state="active"):
        return dict(id=identifier, text=text, type="semantic", project=project, state=state)

    case = {
        "id": "parcel",
        "type": "semantic",
        "scope": "project",
        "memories": [
            parcel("old", "Parcel", state="superseded"),
            parcel("private", "Parcel", project="b"),
            parcel("target", "Parcel collection at Depot 7"),
            parcel("near", "Parcel shipment"),
        ],
        "request": {"query": "parcel", "project": "a"},
    }
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        judge = JSONInferenceProvider("test", client=client)
        filtered = await exercise([case], judge=judge)
    case["required"] = ["target"]
    case["optional"] = []
    assert not score([case], await exercise([case]))[0].passed
    assert score([case], filtered)[0].passed
    assert filtered[0]["context_tokens"] == 5


async def test_filter_receives_only_shortlist_and_can_abstain():
    memory = Memory()
    for content in ["Document", "Longer document text"]:
        await memory.remember("semantic", "mine", content, {"name": "internal"})
    await memory.remember("semantic", "mine", "Private document")
    judge = AsyncMock(return_value=[False])
    assert not await memory.recall("mine", "unrelated", relevance_filter=judge)
    judge.assert_not_awaited()
    assert not await memory.recall(
        "mine", "document", {"name": "internal"}, 1, relevance_filter=judge
    )
    judge.assert_awaited_once_with("document", ["Document"])


@pytest.mark.parametrize("flags", [None, [], ["false"], [1], [True, False]])
async def test_invalid_filter_cannot_leak_hits(flags):
    memory = Memory()
    await memory.remember("semantic", "x", "Owl")
    with pytest.raises(ValueError, match="boolean"):
        await memory.recall("x", "owl", relevance_filter=AsyncMock(return_value=flags))


async def test_filter_cannot_reorder_hits_or_supply_content_for_an_unknown_answer():
    async with JSONInferenceProvider("test") as judge:
        judge._generate = AsyncMock(
            side_effect=[
                {"answer": "Independent answer", "sources": [3, 1]},
                {"answer": "unknown", "sources": [1]},
            ]
        )
        assert await judge.relevance_filter("query", ["a", "b", "c"]) == [True, False, True]
        assert await judge.relevance_filter("query", ["a"]) == [False]


@pytest.mark.parametrize("sources", [[True], [-1], [0], [2], [1, 1]])
async def test_invalid_source_numbers_fail(sources):
    async with JSONInferenceProvider("test") as judge:
        judge._generate = AsyncMock(return_value={"answer": "anything", "sources": sources})
        with pytest.raises(ValueError, match="source"):
            await judge.relevance_filter("question", ["text"])
