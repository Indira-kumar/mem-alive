"""Conservative, source-grounded reconciliation for single-turn corrections."""

import re
from dataclasses import dataclass

from ..schema.memory_schema import Memory

_VALUE = r'(?:"[^"\n]+"|[\w-]+)'
_REPLACEMENT = re.compile(
    rf"(?<!\S)({_VALUE}) (?:instead of|rather than) ({_VALUE})(?=\s|\.$|$)", re.I
)
_SWITCH = re.compile(
    rf"(?:I|we) (switched|changed) (the [\w -]+) from ({_VALUE}) to ({_VALUE})\.?", re.I
)
_MOVE = re.compile(
    rf"(I|we) moved (?:from ({_VALUE}) )?to ({_VALUE})"
    r"(?: yesterday| last (?:week|month))?\.?",
    re.I,
)


def _statement(text: str) -> str:
    text = re.sub(r"^(correction|update):\s*", "", text.strip(), flags=re.I)
    return " ".join(word for word in text.removesuffix(".").casefold().split() if word != "now")


@dataclass(frozen=True)
class Change:
    prefix: str
    old: str | None
    new: str
    suffix: str = ""
    passive: str | None = None
    relocation: bool = False

    @property
    def current(self) -> str:
        return self.prefix + self.new + self.suffix


def parse_change(source: str) -> Change | None:
    """Derive both sides from the user's words. A model cannot choose a target."""
    if re.search(r"\?|\b(?:not|no|never|if|unless|might|would|could|should)\b|n't\b", source, re.I):
        return None
    matches = list(_REPLACEMENT.finditer(source))
    if len(matches) == 1:
        change = matches[0]
        new, old = change.groups()
        return Change(source[: change.start()], old, new, source[change.end() :])
    if switch := _SWITCH.fullmatch(source):
        verb, subject, old, new = switch.groups()
        passive = f"{subject} was {verb} from {old} to {new}"
        return Change(f"{subject} is ", old, new, passive=passive)
    if move := _MOVE.fullmatch(source):
        speaker, old, new = move.groups()
        return Change(f"{speaker} live in ", old, new, ".", relocation=True)
    return None


def location_statement(source: str) -> bool:
    return bool(re.fullmatch(rf"(i|we) (live|work) in {_VALUE}", _statement(source)))


def _attribution(fact: str, source: str) -> str:
    """Resolve model-added speaker attribution only against the current user turn."""
    speaker = re.match(r"(i|we) ", source, re.I)
    if not speaker:
        return fact
    fact = re.sub(
        r"^(?:the )?(?:user|speaker) (?:(?:states|says) (?:that )?they )?",
        speaker[0].casefold(),
        fact,
    )
    return re.sub(r"^(i|we) (live|work|use|prefer)s ", r"\1 \2 ", fact)


def reconcile(
    source: str, facts: list[str], change: Change | None, candidates: list[Memory]
) -> tuple[list[str], list[Memory]]:
    """Check extraction against the source and scoped, active inferred statements."""
    if len(facts) != 1:
        return facts, []
    fact = _attribution(_statement(facts[0]), source)
    if change is None:
        # Preserve I vs we on ingestion. Later changes must match the same speaker.
        if re.match(r"(i|we) ", source, re.I) and fact == _statement(source):
            return [source], []
        return facts, []

    current = _statement(change.current)
    accepted = {current}
    if not change.relocation:
        accepted.add(_statement(source))
    if change.passive:
        accepted.add(_statement(change.passive))
    if fact not in accepted:
        return facts, []

    old = change.old
    if not old:
        # A destination alone cannot disambiguate multiple residences.
        prefix = change.prefix.casefold()
        homes = [
            text.removeprefix(prefix)
            for r in candidates
            if (text := _statement(r.content)).startswith(prefix)
        ]
        if len(homes) != 1 or not re.fullmatch(_VALUE, homes[0]):
            return facts, []
        old = homes[0]
    prior = _statement(change.prefix + old + change.suffix)
    previous = [r for r in candidates if _statement(r.content) == prior]
    active = [r for r in candidates if _statement(r.content) == current]
    if len(previous) > 1 or len(active) > 1:
        return facts, []
    if active:
        return [active[0].content], [] if prior == current else previous
    if previous:
        # Keep the stored subject, spelling and punctuation for stable duplicate identity.
        content, count = re.subn(
            rf"(?<!\S){re.escape(old)}(?=\s|\.$|$)",
            lambda _: change.new,
            previous[0].content,
            flags=re.I,
        )
        if count == 1 and _statement(content) == current:
            return [content], previous
    return facts, []
