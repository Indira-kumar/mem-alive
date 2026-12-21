"""Lossless record snapshots shared by durable stores."""

import json
from dataclasses import asdict
from datetime import datetime

from ..embedding.embedding_provider import unit as normalize
from ..schema.memory_schema import Memory


def encode(memory: Memory) -> str:
    if not memory.id or not memory.namespace or not memory.content.strip():
        raise ValueError("Memory id, namespace, and content must be nonempty")
    if memory.memory_type not in {"semantic", "episodic", "procedural"}:
        raise ValueError("Unknown memory type")
    if memory.vector is not None:
        normalize(memory.vector)
    payload = asdict(memory)
    for key in ("created_at", "updated_at"):
        timestamp = payload[key]
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Memory timestamps must be timezone-aware")
        payload[key] = timestamp.isoformat()
    if not isinstance(memory.metadata, dict):
        raise ValueError("Memory metadata must be an object")
    return json.dumps(payload, allow_nan=False, sort_keys=True)


def decode(payload: str) -> Memory:
    values = json.loads(payload)
    for key in ("created_at", "updated_at"):
        values[key] = datetime.fromisoformat(values[key])
    return Memory(**values)
