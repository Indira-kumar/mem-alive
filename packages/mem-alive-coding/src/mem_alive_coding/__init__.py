"""Repository policy built on the public mem-alive client."""

import json

from mem_alive import Memory, Record


class CodingMemory:
    """Bind a repository and a user's explicit cross-repository defaults."""

    def __init__(self, memory: Memory, *, user: str, repository: str) -> None:
        for name, value in (("user", user), ("repository", repository)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be nonempty text")
            # Reject surrogate code units that JSON would alias to a Unicode scalar.
            value.encode("utf-8")
        # Encode components independently so delimiters in either ID cannot alias another scope.
        self.defaults = memory.scope(json.dumps(["coding", user], separators=(",", ":")))
        self.repository = memory.scope(
            json.dumps(["coding", user, repository], separators=(",", ":"))
        )

    async def decision(self, topic: str) -> Record | None:
        """Prefer a repository decision over the user's default for exactly this topic."""
        local = await self.repository.get_by_key("semantic", topic)
        return local or await self.defaults.get_by_key("semantic", topic)
