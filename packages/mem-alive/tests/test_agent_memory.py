import asyncio
import hashlib
from unittest.mock import AsyncMock

import pytest
from mem_alive.backend.sqlite_backend import SQLiteBackend
from mem_alive.core.agent_memory import AgentMemory
from mem_alive.embedding.embedding_provider import EmbeddingProvider

CURRENT = "The billing service uses PostgreSQL as its primary database."


class FixedEmbedding(EmbeddingProvider):
    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class ScriptedInference:
    def __init__(self):
        self.contexts = []

    async def extract(self, messages, *, context=None):
        self.contexts.append(context)
        return [m["content"] for m in messages]

    async def extract_entities(self, texts):
        return [[] for text in texts]

    async def summarize(self, previous_summary, messages):
        return (previous_summary + " " + " ".join(m["content"] for m in messages)).strip()


@pytest.fixture
async def memory(tmp_path):
    async with AgentMemory(
        SQLiteBackend(tmp_path / "memory.sqlite3"), FixedEmbedding(), ScriptedInference()
    ) as instance:
        yield instance


async def test_exact_duplicate_noop_and_corrections_accumulate(memory):
    first = await memory.add([{"role": "user", "content": "Use SQLite"}], "project")
    repeated = await memory.add([{"role": "user", "content": "Use SQLite"}], "project")
    correction = await memory.add([{"role": "user", "content": "Now use PostgreSQL"}], "project")
    assert repeated[0]["event"] == "NONE"
    assert repeated[0]["memory"]["id"] == first[0]["memory"]["id"]
    assert correction[0]["event"] == "ADD"
    assert len(await memory.list("project")) == 2
    assert len(await memory.history(first[0]["memory"]["id"], "project")) == 1


async def test_context_is_persisted_and_scoped(memory):
    await memory.add([{"role": "user", "content": "Private secret"}], "private")
    await memory.add([{"role": "user", "content": CURRENT}], "project")
    await memory.add([{"role": "user", "content": "It handles billing"}], "project")
    context = memory.inference.contexts[-1]
    assert "Private secret" not in str(context)
    assert CURRENT in context["summary"]
    assert CURRENT in context["relevant_memories"]
    assert CURRENT in context["recent_memories"]
    assert context["recent_messages"] == [{"role": "user", "content": CURRENT}]
    assert "current_date" in context


@pytest.mark.parametrize("failure", ["exception", "wrong_count"])
async def test_failed_entity_extraction_does_not_write_memory_or_context(memory, failure):
    class FailingEntities(ScriptedInference):
        async def extract_entities(self, texts):
            if failure == "exception":
                raise RuntimeError("model unavailable")
            return []

    memory.inference = FailingEntities()
    with pytest.raises((RuntimeError, ValueError)):
        await memory.add([{"role": "user", "content": CURRENT}], "project")
    assert await memory.list("project") == []
    assert await memory.db.get_summary("project") == ""
    assert await memory.db.recent_messages("project") == []
    assert await memory.db.revision("project") == 0


async def test_embedding_failure_during_commit_has_no_partial_writes(memory):
    class FailingEmbedding(FixedEmbedding):
        calls = 0

        async def embed(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("model unavailable")
            return await super().embed(texts)

    memory.embeddings = FailingEmbedding()
    with pytest.raises(RuntimeError, match="unavailable"):
        await memory.add([{"role": "user", "content": "Keep this fact"}], "project")
    assert await memory.list("project") == []
    assert await memory.db.get_summary("project") == ""
    assert await memory.db.recent_messages("project") == []


async def test_explicit_update_delete_and_history_are_scoped(memory):
    added = await memory.add([{"role": "user", "content": CURRENT}], "project", infer=False)
    id = added[0]["memory"]["id"]
    assert await memory.get(id, "other") is None
    with pytest.raises(KeyError):
        await memory.update(id, "stolen", "other")
    await memory.delete(id, "other")
    assert await memory.history(id, "other") == []
    updated = await memory.update(id, "Use MySQL", "project")
    assert updated["id"] == id
    assert updated["content"] == "Use MySQL"
    assert updated["content_hash"] == hashlib.sha256(b"Use MySQL").hexdigest()
    assert "mysql" in updated["keywords"]
    await memory.delete(id, "project")
    assert await memory.get(id, "project") is None
    history = await memory.history(id, "project")
    assert [entry["event"] for entry in history] == ["ADD", "UPDATE", "DELETE"]
    assert history[0]["after"]["content"] == CURRENT
    assert history[-1]["before"]["content"] == "Use MySQL"
    assert all("vector" not in entry["before"] for entry in history if entry["before"])


async def test_raw_mode_skips_all_language_model_calls(memory):
    class UnavailableInference:
        def __getattr__(self, name):
            raise AssertionError(f"Raw add must not call {name}")

    memory.inference = UnavailableInference()
    try:
        events = await memory.add([{"role": "user", "content": "Raw text"}], "project", infer=False)
        assert events[0]["event"] == "ADD"
    finally:
        memory.inference = ScriptedInference()


@pytest.mark.parametrize("vectors", [[], [[0.0, 0.0]], [[float("nan"), 1.0]]])
async def test_invalid_embeddings_fail_without_writes(memory, vectors):
    class InvalidEmbedding(FixedEmbedding):
        async def embed(self, texts):
            return vectors

    memory.embeddings = InvalidEmbedding()
    with pytest.raises(ValueError, match="embedding"):
        await memory.add([{"role": "user", "content": "fact"}], "project")
    assert await memory.list("project") == []


async def test_updated_content_deduplicates_to_existing_id(memory):
    first = await memory.add([{"role": "user", "content": "Use SQLite"}], "project", infer=False)
    id = first[0]["memory"]["id"]
    await memory.update(id, "Use PostgreSQL", "project")
    duplicate = await memory.add(
        [{"role": "user", "content": "Use PostgreSQL"}], "project", infer=False
    )
    assert duplicate[0]["event"] == "NONE"
    assert duplicate[0]["memory"]["id"] == id
    assert len(await memory.list("project")) == 1
    assert [item["event"] for item in await memory.history(id, "project")] == ["ADD", "UPDATE"]


async def test_explicit_correction_preserves_history_and_supports_reversal(memory):
    async def say(text):
        return (await memory.add([{"role": "user", "content": text}], "travel"))[0]

    first = await say("We live in Rome.")
    await say("We work in Rome.")
    changed = await say("We now live in Lima instead of Rome.")
    assert changed["memory"]["content"] == "We live in Lima."
    repeated = await say("We live in Lima.")
    assert repeated == {"event": "NONE", "memory": changed["memory"]}
    old_id = first["memory"]["id"]
    assert (await memory.get(old_id, "travel"))["superseded"]
    assert [h["event"] for h in await memory.history(old_id, "travel")] == ["ADD", "UPDATE"]
    assert {r["content"] for r in await memory.search("location", "travel")} == {
        "We live in Lima.",
        "We work in Rome.",
    }
    assert not (await say("We live in Rome."))["memory"]["superseded"]


@pytest.mark.parametrize(
    "role,text",
    [
        ("assistant", "We live in Lima instead of Rome."),
        ("user", "We do not live in Lima instead of Rome."),
        ("user", "Should we live in Lima instead of Rome?"),
        ("user", "We work in Lima instead of Rome."),
        ("user", "We live in Lima instead of Rome during winter."),
        ("user", "We live in Lima."),
    ],
)
async def test_unsupported_change_cannot_retire_an_observation(memory, role, text):
    (first,) = await memory.add([{"role": "user", "content": "We live in Rome."}], "travel")
    await memory.add([{"role": role, "content": text}], "travel")
    assert not (await memory.get(first["memory"]["id"], "travel"))["superseded"]


async def test_exact_namespace_and_raw_input_are_shared_with_portable_client(memory):
    from mem_alive import Memory

    portable = Memory(memory.embeddings, memory.db)
    (event,) = await memory.add([{"role": "user", "content": "  raw  "}], " user ", infer=False)
    identifier = event["memory"]["id"]
    assert await memory.list("user") == []
    assert await portable.get("user", identifier) is None
    record = await portable.get(" user ", identifier)
    assert record is not None and record.content == "  raw  "
    await memory.delete(identifier, "user")
    assert (await memory.get(identifier, " user "))["namespace"] == " user "


async def test_slow_provider_does_not_block_other_namespaces_or_see_caller_mutations(memory):
    started, resume = asyncio.Event(), asyncio.Event()

    class WaitingEmbedding(FixedEmbedding):
        async def embed(self, texts):
            if texts == ["original"]:
                started.set()
                await resume.wait()
            return await super().embed(texts)

    memory.embeddings = WaitingEmbedding()
    messages = [{"role": "user", "content": "original"}]
    metadata = {"nested": {"tags": ["one"]}}
    async with asyncio.TaskGroup() as tasks:
        pending = tasks.create_task(memory.add(messages, "slow", metadata))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            messages[0]["content"] = "changed"
            metadata["nested"]["tags"].append("two")
            await asyncio.wait_for(memory.add(messages, "other", infer=False), timeout=2)
        finally:
            resume.set()
    stored = pending.result()[0]["memory"]
    assert stored["metadata"] == {"nested": {"tags": ["one"]}}
    assert stored["content"] == "original"
    assert await memory.db.recent_messages("slow") == [{"role": "user", "content": "original"}]


@pytest.mark.parametrize("metadata", [[], {1: "label"}, {"nested": (1, 2)}, {"n": float("nan")}])
async def test_invalid_metadata_rejected_before_inference(memory, metadata):
    with pytest.raises(ValueError):
        await memory.add([{"role": "user", "content": "test"}], "x", metadata)
    assert not memory.inference.contexts
    with pytest.raises(ValueError):
        await memory.search("test", "x", metadata=metadata)


@pytest.mark.parametrize(
    "method,result",
    [
        ("extract", "Redis"),
        ("extract", [{}]),
        ("extract", ["a" * 16001]),
        ("extract_entities", ["Redis"]),
        ("extract_entities", [["x"] * 21]),
        ("summarize", None),
        ("summarize", "a" * 16001),
    ],
)
async def test_malformed_custom_provider_is_atomic(memory, method, result):
    setattr(memory.inference, method, AsyncMock(return_value=result))
    with pytest.raises(ValueError):
        await memory.add([{"role": "user", "content": "fact"}], "x")
    assert await memory.db.revision("x") == 0


async def test_extraction_cannot_contradict_user_or_change_other_metadata(memory):
    (original,) = await memory.add(
        [{"role": "user", "content": "We live in Rome."}], "x", {"id": 1}
    )
    message = [{"role": "user", "content": "We live in Lima instead of Rome."}]
    await memory.add(message, "x", {"id": True})
    memory.inference.extract = AsyncMock(return_value=["We do not live in Lima."])
    await memory.add(message, "x", {"id": 1})
    assert not (await memory.get(original["memory"]["id"], "x"))["superseded"]


async def test_failed_correction_rolls_back_original_and_context(memory):
    await memory.add([{"role": "user", "content": "We live in Rome."}], "x")
    before = await memory.list("x")
    memory.inference.extract_entities = AsyncMock(return_value=[])
    with pytest.raises(ValueError):
        await memory.add([{"role": "user", "content": "We live in Lima instead of Rome."}], "x")
    assert await memory.list("x") == before
    assert len(await memory.db.recent_messages("x")) == 1


async def test_conversation_cannot_retire_raw_capture(memory):
    (first,) = await memory.add([{"role": "user", "content": "We live in Rome."}], "x", infer=False)
    await memory.add([{"role": "user", "content": "We live in Lima instead of Rome."}], "x")
    assert not (await memory.get(first["memory"]["id"], "x"))["superseded"]


async def test_corrected_text_present_in_another_scope_remains_recallable_in_both(memory):
    async def say(text, staff):
        (event,) = await memory.add(
            [{"role": "user", "content": text}], "x", {"staff": staff, "region": "Québec"}
        )
        return event

    other = await say("We live in Lima.", 1)
    await say("We live in Rome.", True)
    changed = await say("We now live in Lima instead of Rome.", True)
    assert changed["event"] == "ADD"
    assert changed["memory"]["id"] != other["memory"]["id"]
    for staff in (1, True):
        hits = await memory.search("location", "x", metadata={"staff": staff})
        assert [hit["content"] for hit in hits] == ["We live in Lima."]
        assert (await say("We live in Lima.", staff))["event"] == "NONE"


@pytest.mark.parametrize("prefix", ["We do not use", "If we use", "We never use"])
async def test_qualified_prior_is_not_an_unconditional_change(memory, prefix):
    (original,) = await memory.add([{"role": "user", "content": f"{prefix} tea."}], "x")
    await memory.add([{"role": "user", "content": f"{prefix} water rather than tea."}], "x")
    assert not (await memory.get(original["memory"]["id"], "x"))["superseded"]


async def test_repeat_explicit_change_and_quoted_multiword_values(memory):
    async def add(text):
        (event,) = await memory.add([{"role": "user", "content": text}], "x")
        return event

    await add('Our office is in "New York".')
    message = 'Our office is in "San Jose" rather than "New York".'
    changed = await add(message)
    assert changed["memory"]["content"] == 'Our office is in "San Jose".'
    assert await add(message) == {"event": "NONE", "memory": changed["memory"]}


async def test_reported_speech_preserves_speaker_work_and_history_after_restart(tmp_path):
    path = tmp_path / "travel.db"
    inference = ScriptedInference()
    inference.extract = AsyncMock(
        side_effect=[
            ["The user lives in Rome."],
            ["The user states they live in Rome."],
            ["The user states they work in Rome."],
            ["The user now lives in Lima."],
            ["The user lives in Lima."],
        ]
    )
    async with AgentMemory(SQLiteBackend(path), FixedEmbedding(), inference) as client:

        async def say(text):
            (event,) = await client.add([{"role": "user", "content": text}], "travel")
            return event

        await say("I live in Rome.")
        old = await say("We live in Rome.")
        await say("We work in Rome.")
        current = await say("We now live in Lima instead of Rome.")
        assert await say("We live in Lima.") == {"event": "NONE", "memory": current["memory"]}

    async with AgentMemory(SQLiteBackend(path), FixedEmbedding(), inference) as reopened:
        hits = await reopened.search("Where do we live?", "travel")
        assert {hit["content"] for hit in hits} == {
            "I live in Rome.",
            "We live in Lima.",
            "We work in Rome.",
        }
        history = await reopened.history(old["memory"]["id"], "travel")
        assert [h["event"] for h in history] == ["ADD", "UPDATE"]
        assert history[-1]["after"]["superseded"]


@pytest.mark.parametrize("place", ["Oslo", "Paris"])
async def test_move_requires_unambiguous_home_in_exact_scope(memory, place):
    async def say(text, metadata):
        return await memory.add([{"role": "user", "content": text}], "x", metadata)

    await say("I live in Oslo.", {"id": 1})
    await say("I live in Paris.", {"id": 1})
    await say("I live in Oslo.", {"id": True})
    await say("I live in Oslo.", {"id": 1, "extra": 2})
    memory.inference.extract = AsyncMock(return_value=["I live in Madrid."])
    await say("I moved to Madrid yesterday.", {"id": 1})
    assert all(not r["superseded"] for r in await memory.list("x"))
    await say(f"I moved from {place} to Madrid.", {"id": 1})
    retired = [r for r in await memory.list("x") if r["superseded"]]
    assert len(retired) == 1 and retired[0]["content"] == f"I live in {place}."
    assert retired[0]["metadata"].keys() == {"id"}
    assert type(retired[0]["metadata"]["id"]) is int


@pytest.mark.parametrize(
    "text,extraction",
    [
        ("I moved to Slack.", "I moved to Slack."),
        ("I moved to Berlin last week.", "I live in Boston."),
        ("I moved to Berlin last week.", "I do not live in Berlin."),
        ("I moved to Berlin temporarily.", "I live in Berlin."),
        ("We moved to Berlin.", "We live in Berlin."),
        ("I might move to Berlin.", "I live in Berlin."),
        ("I moved to Berlin?", "I live in Berlin."),
        ("I moved to Berlin last week.", "My colleague lives in Berlin."),
    ],
)
async def test_unsupported_move_keeps_home(memory, text, extraction):
    (home,) = await memory.add([{"role": "user", "content": "I live in Oslo."}], "x")
    memory.inference.extract = AsyncMock(return_value=[extraction])
    await memory.add([{"role": "user", "content": text}], "x")
    assert await memory.get(home["memory"]["id"], "x") == home["memory"]


async def test_switch_matches_subject_and_value_outside_recent_window(memory):
    async def say(text):
        return await memory.add([{"role": "user", "content": text}], "x")

    await say("The production database is MySQL.")
    await say("The staging database is MySQL.")
    for i in range(12):
        await say(f"Note {i}.")
    memory.inference.extract = AsyncMock(
        return_value=["The production database was switched from MySQL to PostgreSQL."]
    )
    change = "We switched the production database from MySQL to PostgreSQL."
    (event,) = await say(change)
    assert event["memory"]["content"] == "The production database is PostgreSQL."
    assert await say(change) == [{"event": "NONE", "memory": event["memory"]}]
    assert [r["content"] for r in await memory.list("x") if r["superseded"]] == [
        "The production database is MySQL."
    ]


async def test_personal_location_queries_preserve_named_subjects_and_qualifiers(memory):
    await memory.add([{"role": "user", "content": "We work in Oslo."}], "x")
    memory.embeddings.embed = AsyncMock(return_value=[[1.0, 0.0]])
    memory.inference.extract_entities = AsyncMock(return_value=[[]])
    await memory.search("Where do we currently work?", "x")
    memory.embeddings.embed.assert_awaited_once_with(["We work in"])
    memory.inference.extract_entities.assert_not_awaited()
    for question in ["Where do we work in winter?", "Where do I live with Sam?"]:
        await memory.search(question, "x")
        memory.embeddings.embed.assert_awaited_with([question])
        memory.inference.extract_entities.assert_awaited_with([question])


async def test_implicit_move_does_not_guess_between_simple_and_qualified_homes(memory):
    for text in ["I live in Oslo.", "I live in New York during summer."]:
        await memory.add([{"role": "user", "content": text}], "x")
    memory.inference.extract = AsyncMock(return_value=["I live in Paris."])
    await memory.add([{"role": "user", "content": "I moved to Paris."}], "x")
    assert all(not record["superseded"] for record in await memory.list("x"))


async def test_preference_correction_preserves_the_original_speaker(memory):
    memory.inference.extract = AsyncMock(
        side_effect=[["The user prefers tea."], ["The user prefers coffee."]]
    )
    await memory.add([{"role": "user", "content": "I prefer tea."}], "x")
    await memory.add([{"role": "user", "content": "I prefer coffee rather than tea."}], "x")
    assert [h["content"] for h in await memory.search("drink", "x")] == ["I prefer coffee."]
