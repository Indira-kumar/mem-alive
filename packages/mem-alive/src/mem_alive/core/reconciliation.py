"""Conservative, source-grounded reconciliation for single-turn corrections."""

import re

from ..schema.memory_schema import Memory, matches_metadata

_VALUE = r'(?:"[^"\n]+"|[\w-]+)'
_REPLACEMENT = re.compile(
    rf"(?<!\S)({_VALUE}) (?:instead of|rather than) ({_VALUE})(?=\s|\.$|$)", re.IGNORECASE
)


def _statement(text: str) -> str:
    text = re.sub(r"^(correction|update):\s*", "", text.strip(), flags=re.IGNORECASE)
    return " ".join(word for word in text.removesuffix(".").casefold().split() if word != "now")


def reconcile(
    messages: list[dict[str, str]], facts: list[str], candidates: list[Memory], metadata: dict
) -> tuple[list[str], list[Memory]]:
    """Only supersede when the user, extraction and entire prior statement agree.

    Model similarity and locations of shared words are insufficient evidence.
    Unsupported phrasing, questions and ambiguous matches stay additive.
    """
    if len(messages) != 1 or messages[0]["role"] != "user" or len(facts) != 1:
        return facts, []
    source = messages[0]["content"].strip()
    matches = list(_REPLACEMENT.finditer(source))
    if len(matches) != 1 or re.search(r"\?|\b(?:not|no|never|if|unless)\b|n't\b", source, re.I):
        return facts, []
    change = matches[0]
    new, old = change.groups()
    prefix, suffix = source[: change.start()], source[change.end() :]
    prior = _statement(prefix + old + suffix)
    current = _statement(prefix + new + suffix)
    if prior == current or _statement(facts[0]) not in {current, _statement(source)}:
        return facts, []

    eligible = {
        record.id: record
        for record in candidates
        if record.inferred
        and record.memory_type == "semantic"
        and record.metadata.keys() == metadata.keys()
        and matches_metadata(record.metadata, metadata)
    }
    previous = [r for r in eligible.values() if _statement(r.content) == prior]
    active = [r for r in eligible.values() if _statement(r.content) == current]
    if len(previous) > 1 or len(active) > 1:
        return facts, []
    if active:
        return [active[0].content], previous
    if previous:
        # Keep the stored subject, spelling and punctuation for stable duplicate identity.
        content, count = re.subn(
            rf"(?<!\S){re.escape(old)}(?=\s|\.$|$)",
            lambda _: new,
            previous[0].content,
            flags=re.IGNORECASE,
        )
        if count == 1 and _statement(content) == current:
            return [content], previous
    return facts, []
