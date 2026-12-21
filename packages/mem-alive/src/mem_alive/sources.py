"""Turn host-supplied media into searchable text without owning the source system."""

import asyncio
import json
import mimetypes
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    """An input payload and optional opaque reference. Only the extracted text is indexed."""

    data: object
    media_type: str = "text/plain"
    uri: str | None = None

    def __post_init__(self) -> None:
        if self.uri is not None and (not isinstance(self.uri, str) or not self.uri.strip()):
            raise ValueError("source uri must be nonempty text")
        if not isinstance(self.media_type, str) or self.media_type.count("/") != 1:
            raise ValueError("expected a media type such as text/plain")
        if not all(self.media_type.split("/")) or any(
            c.isspace() or c == ";" for c in self.media_type
        ):
            raise ValueError("use a bare media type without parameters")

    @classmethod
    async def from_file(cls, path: str | Path, *, media_type: str | None = None) -> "Source":
        """Read a local file off the event loop. For large files, supply chunks instead."""
        file = Path(path).absolute()
        kind = media_type or mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        return cls(await asyncio.to_thread(file.read_bytes), kind, file.as_uri())


Extractor = Callable[[Source], Awaitable[str]]


async def extract(source: Source, extractors: Mapping[str, Extractor]) -> str:
    kind = source.media_type.lower()
    if kind in extractors:
        return await extractors[kind](source)
    data = source.data
    if kind.startswith("text/"):
        if isinstance(data, bytes):
            return data.decode("utf-8")
        if isinstance(data, str):
            return data
        raise TypeError("text sources require str or UTF-8 bytes")
    if kind == "application/json" or kind.endswith("+json"):
        if isinstance(data, (str, bytes)):
            data = json.loads(data)
        return json.dumps(
            data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
    raise ValueError(f"Register an extractor for {kind}")
