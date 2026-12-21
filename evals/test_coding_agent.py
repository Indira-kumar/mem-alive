"""Offline checks of the paired adapter and task oracles, without claims about a model."""

import json

import httpx
import pytest

from .coding import load_cases, score
from .coding_agent import run
from .coding_tools import WORKFLOWS, execute


async def test_fresh_sessions_deliver_only_recalled_content():
    prompts = []

    def respond(request):
        payload = json.loads(request.content)
        prompt = json.loads(payload["messages"][-1]["content"])
        prompts.append(prompt)
        # A constant choice deliberately fails some real tasks, even with correct context.
        return httpx.Response(
            200,
            json={
                "done": True,
                "prompt_eval_count": 10,
                "message": {"content": '{"workflow":"A"}'},
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://eval"
    ) as client:
        report = await run(client, "fixture", 2)

    assert len(prompts) == 32
    assert not report["passed"]
    for result in score(load_cases(), report["runs"]):
        assert result.required_context_recall == result.context_precision == 1
    for off, on in zip(prompts[::2], prompts[1::2]):
        assert off == {**on, "context": []}
        assert set(on) == {"task", "context", "workflows"}
        for note in on["context"]:
            if note["status"] == "active":
                assert set(note) == {"text", "status"}
            else:
                expected = {"candidate": 1, "established": 2}[note["status"]]
                assert note["verified_successes"] == note["attempts"] == expected


@pytest.mark.parametrize(
    "family,accepted",
    [
        ("callback", "patch, integration, unit"),
        ("parser", "parse, format, test, review"),
        ("cache", "sqlite"),
        ("migration", "backfill, constrain"),
        ("queue", "inspect, trial restart, verify"),
        ("retry", "retry 5xx"),
    ],
)
def test_oracles_check_results_and_reject_alternatives(family, accepted):
    for workflow in WORKFLOWS[family]:
        passed, artifact = execute(family, workflow)
        assert passed == (workflow == accepted)
        assert artifact
    with pytest.raises(ValueError):
        execute(family, "unlisted")


def test_queue_procedure_requires_evidence_and_preconditions():
    for workflow in WORKFLOWS["queue"]:
        passed, artifact = execute("queue", workflow, established=True)
        assert passed == (workflow == "inspect, established restart, verify")
        if passed:
            assert artifact == {"restarts": [True, False], "pending": [0, 0]}
