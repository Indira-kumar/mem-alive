#!/usr/bin/env bash
# Run the same offline gates on a checkout, pull request or release.
set -euo pipefail

run=(uv run --locked --package mem-alive --all-extras --group dev)
"${run[@]}" ruff check .
"${run[@]}" ty check
"${run[@]}" pytest -q
"${run[@]}" python -m evals.core --strict
"${run[@]}" python -m evals.platform
"${run[@]}" python -m evals.portable
"${run[@]}" python -m evals.sqlite
"${run[@]}" python -m evals.indexed
"${run[@]}" python -m evals.agent_memory
"${run[@]}" python -m evals.hybrid
"${run[@]}" python -m evals.mcp
uv run --locked --isolated --no-editable --package mem-alive-coding --no-dev python -m evals.coding_mcp
