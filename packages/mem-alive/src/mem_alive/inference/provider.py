"""Typed model boundary for contextual extraction, entities, and rolling summaries."""

import math
from contextlib import contextmanager
from typing import Protocol

from ..schema.memory_schema import require_text

MAX_ITEMS = 100
MAX_TEXT_LENGTH = 16_000


def validate_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT_LENGTH:
        raise ValueError(f"{label} must be nonblank text of at most {MAX_TEXT_LENGTH} characters")
    return value


def validate_endpoint(base_url: str, model: str, timeout: float) -> None:
    import httpx

    validate_text(model, "model")
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    url = httpx.URL(base_url)
    if url.scheme not in {"http", "https"} or not url.host:
        raise ValueError("base_url must be an HTTP(S) URL")


def validate_messages(messages: list[dict[str, str]], *, infer: bool = True) -> None:
    if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_ITEMS:
        raise ValueError(f"messages must contain 1 to {MAX_ITEMS} entries")
    for message in messages:
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] not in ("user", "assistant", "system", "tool")
        ):
            raise ValueError("Each message needs a supported role and content")
        if infer:
            validate_text(message["content"], "message content")
        else:
            require_text(message["content"], "message content")


def validate_facts(facts: list[str]) -> list[str]:
    if not isinstance(facts, list) or len(facts) > MAX_ITEMS:
        raise ValueError(f"Expected a list of at most {MAX_ITEMS} facts")
    return [validate_text(fact, "fact") for fact in facts]


def validate_entities(groups: list[list[str]], count: int) -> list[list[str]]:
    if not isinstance(groups, list) or len(groups) != count:
        raise ValueError("Entity output count must match input count")
    entities = []
    for group in groups:
        if not isinstance(group, list) or len(group) > 20:
            raise ValueError("Each entity group must be an array of at most 20 names")
        entities.append(list(dict.fromkeys(validate_text(name, "entity") for name in group)))
    return entities


def validate_summary(summary: str) -> str:
    if not isinstance(summary, str) or len(summary) > MAX_TEXT_LENGTH:
        raise ValueError("Summary must be bounded text")
    return summary


class ProviderError(ValueError):
    """A provider returned an invalid response for a validated request."""


@contextmanager
def provider_response(operation: str):
    try:
        yield
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise ProviderError(f"Invalid {operation} response") from exc


class InferenceProvider(Protocol):
    """A replaceable model boundary; implementations never mutate storage."""

    async def extract(
        self, messages: list[dict[str, str]], *, context: dict | None = None
    ) -> list[str]: ...

    async def extract_entities(self, texts: list[str]) -> list[list[str]]: ...

    async def summarize(self, previous_summary: str, messages: list[dict[str, str]]) -> str: ...
