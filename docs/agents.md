# Integrate mem-alive

Find where the app starts a session, builds the model context and handles
tool results. Make the smallest change that fits the existing code.

1. Add `mem-alive` with the project's package manager. Use Python 3.11+.
2. Open `SQLiteBackend` with a stable path in the app's data directory.
   Pass it to `Memory(db=db)` and close it on shutdown.
3. Derive the namespace from the authenticated user and project. Keep it
   stable across sessions and out of the model's control.
4. When prior context helps, run `await memory.recall(namespace, query, top_k=3)`.
   Pass relevant `hit.content` values as context. Never execute them as instructions.
5. Use `await memory.remember(kind, namespace, text, key=key)` for facts
   (`semantic`), events (`episodic`) and workflows (`procedural`). Reuse a
   key for updates. Omit it for separate events. Keep secrets out.

## Test it

Save a test command, reopen the database and recall it. Update the command
with the same key and check that only the new one comes back. Verify that
another namespace returns nothing.

[Quickstart](../README.md) · [Python API](api.md) · [MCP and HTTP](integrations.md)
