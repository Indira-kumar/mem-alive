# Memory evaluation suite

These evals are the executable starting point for the [product contract](../docs/evals-context-handoff.md). They test observable behavior, not a database layout or score formula. The suite is intentionally split by cost and capability.

| Layer | Corpus | Runner | Current status |
| --- | --- | --- | --- |
| Application scopes | Travel, education and fulfillment sharing a SQLite database | `python -m evals.platform` | Seven offline checks across a restart. |
| Core recall | Seven fixed-vector probes | `python -m evals.core --strict` | Required for release. |
| Portable client | Travel agent using SQLite across sessions | `python -m evals.portable` | Thirteen offline checks including verified procedure outcomes. Add `--live` for nine with real embeddings. |
| Future core contracts | Eleven event/evidence/state scenarios in `core_contracts.json` | `python -m evals.contracts RESULTS.json` | The portable client covers individual writes, outcome tracking and deletion. The full event and evidence contract is still open. |
| Retrieval quality | Seven held-out queries in `retrieval_cases.json` | `python -m evals.retrieval RESULTS.json` | [Run the portable adapter](../docs/retrieval.md). |
| Coding MCP product | Four separate stdio server processes | `uv run --locked --isolated --no-editable --package mem-alive-coding --no-dev python -m evals.coding_mcp` | Nine offline checks of [repository memory](../packages/mem-alive-coding/README.md). |
| Coding agent outcome | Eight paired fresh-session scenarios in `coding_cases.json` | `python -m evals.coding RESULTS.json` | [Run bounded workflow trials](../docs/outcomes.md). |

The grader mutation tests run without models, services, or network:

```bash
UV_CACHE_DIR=/tmp/mem-alive-uv-cache uv run --package mem-alive --group dev pytest -q evals
```

Run the portable client gates from the root.

```bash
uv run --locked --package mem-alive --group dev python -m evals.core --strict
uv run --locked --package mem-alive --group dev python -m evals.portable
python evals/release_workflow.py
```

Use `--strict` in automation. Without it the core runner prints diagnostics and can exit successfully when a probe fails. The release dry run builds distributions in a temporary checkout and executes the offline portable and platform evals and both README quickstarts against an isolated wheel install.

With Ollama running locally and `embeddinggemma` installed, run
`uv run --locked --package mem-alive --extra ollama python -m evals.portable --live`.
The live run uses paraphrases for the three top-1 queries. Both modes use a
fixture captioner for the image. Only the offline run checks English question
words and a single term in a longer text file. See the [verification record](../docs/portable-memory.md).

## What each layer checks

`core.py` uses fixed nonzero vectors to isolate memory-store behavior from embedding quality. Each case has a separate backend. Exact content identity makes missing, extra, duplicate, and stale context visible. The probes cover namespace and metadata isolation, semantic version visibility, compatible facts, distinct episodes, abstention, and a global `top_k` request.

The core contracts describe source events, queries, expected final state, and occasional intermediate states, including a non-coding travel preference. An adapter should observe the events, process them, query the memory layer, and normalize its output. In particular, the procedure case checks that an agent claim alone does not promote a procedure, one observed success creates a candidate, and a separate observed success can establish it. The scorer follows each memory's evidence IDs to source event IDs; a memory claiming provenance without an evidence record fails.

The retrieval corpus has exact names and paths, paraphrases, a two-entity query, a changed value, a user/project collision, an older relevant episode, and a near-match where the correct answer is empty. `required` memories must appear; `optional` memories may appear; every other hit counts as wrong. Reports expose recall, context precision, wrong-memory count, context tokens, latency, type, and scope. No numeric latency or quality threshold is invented before a live baseline.

The coding corpus keeps session-A source events separate from session-B task text. Each case requires a memory-on and memory-off run with the same model, tools, checkout state, and session-B prompt. The scorer rejects pairs whose `condition` values differ. The adapter must grade the *actual task artifact* using the case's oracle; an agent statement that it succeeded is not an oracle. The scorer requires task success, correct delivered context, no extra context, and no user restatement. It also reports whether memory-on regressed relative to memory-off. Repeated pairs can use distinct `trial_id` values, and the report shows per-case success rates. The eight scenarios cover correction, scope exception, cross-project general practice, changed decision, earlier failure, candidate and established procedures, and abstention.

## Adapter result format

Adapters own product integration. They translate implementation IDs into the fixture's semantic keys and emit a JSON object with a `runs` array. Run each fixture in an isolated state. A model-dependent adapter should include provider, model, version, generation settings, date, run seed, and oracle logs alongside the scored fields. Keep agent-visible input separate from gold labels and scoring code.

Core contract run example:

```json
{
  "runs": [{
    "case_id": "provenance-chain",
    "final": {
      "recall": {"q1": ["billing-db"]},
      "records": {"billing-db": {"type": "semantic", "state": "active", "evidence_ids": ["ev1"]}},
      "evidence": {"ev1": {"source_event_id": "e1"}}
    },
    "after": {}
  }]
}
```

For a case with `expect_after`, add a normalized state under each named event ID in `after`. The core scorer checks record identity, type, state, recall, review/inspect lists where specified, source provenance, and counts derived from the supplied records and evidence. `inspectable` means every record available through inspection, including active and superseded records. The scorer does not rely on an adapter's self-reported count.

Retrieval run example:

```json
{"runs": [{"case_id": "exact-entity-and-path", "hit_ids": ["target"], "context_tokens": 27, "latency_ms": 3.2}]}
```

Coding run example (one pair; the full file needs one pair per case):

```json
{"runs": [
  {"case_id": "correction-after-failed-approach", "trial_id": "1", "mode": "off", "task_passed": false, "delivered_context": [], "condition": {"model": "provider/model-version", "tools_hash": "abc", "repo_state_hash": "def", "task": "Fix the callback regression in the same repository."}},
  {"case_id": "correction-after-failed-approach", "trial_id": "1", "mode": "on", "task_passed": true, "delivered_context": [{"id": "integration-first", "status": "active"}], "user_restatements": 0, "condition": {"model": "provider/model-version", "tools_hash": "abc", "repo_state_hash": "def", "task": "Fix the callback regression in the same repository."}}
]}
```

`task_passed` must come from the independently executed task oracle. Memory-on runs must explicitly provide `delivered_context` and `user_restatements`, including `[]` and `0` when nothing was delivered or restated. Store the command, exit status, workspace snapshot, and agent trace with the run so reviewers can audit it. A memory-on run that injects the expected fact but makes the task worse fails.

## Baseline and next integration steps

The original client scored **5/7** on 2026-10-18. The rewrite retains the required and allowed texts and the same result budgets. The replacement scenario now supplies a shared `service-db` key on the two writes. Unkeyed writes deliberately coexist, even with identical vectors. The current **7/7** measures explicit replacement, compatible fact retention and global ranking. It does not measure contradiction inference.

The eleven general event and evidence contracts still need a product adapter.
The retrieval and paired task runners use the public client and separate scoring
from the host. Run `python -m evals.indexed` for a deterministic comparison of
scoped reads and exact-vector self matches in SQLite and LanceDB. Report failures by capture, extraction, reconciliation, indexing, candidate generation, ranking, delivery, or agent use. Keep observed model/configuration and run variance with every live baseline.

## Local agent memory candidate

The optional `AgentMemory` service adds conversation extraction and hybrid ranking.
These checks exercise the conversation path separately from portable recall.

Run these with `uv run --package mem-alive --all-extras --group dev python -m`:

- `evals.sqlite` covers twelve erasure, persistence, isolation, entity cleanup, audit, identity and concurrency checks.
- `evals.agent_memory` runs fourteen conversation checks, including home versus work, a move, a database switch and a platform change. Scripted inference is the default. Use `--live` for Ollama extraction and embeddings.
- `evals.hybrid`: five ranking checks, including candidate boundaries and independently computed entity weights.
- `evals.mcp`: nine real MCP SDK/HTTP protocol checks over persistent SQLite.

Deterministic runs isolate orchestration from model quality. The grader
mutation tests supply a false correction containing the expected word, a
stale search hit and a missing duplicate event. Each must fail its check.

## Repeat live evals

With Ollama running, install `embeddinggemma` and `qwen3:4b`. From the
repository root, run the default five trials per suite.

```sh
uv run --locked --package mem-alive --extra agent python -m evals.live
```

For machines with other local models, pass their exact Ollama names.
The following reproduces the [recorded configurations](../docs/portable-memory.md#live-repeatability)
when those local 16K variants are installed.

```sh
uv run --locked --package mem-alive --extra agent python -m evals.live \
  --trials 5 --models qwen3:4b qwen3:4b-16k qwen3:14b-16k
```

The runner executes portable retrieval once per trial and conversation
extraction once per model per trial, sequentially. Each uses a fresh database.
Every completed trial prints one JSON line. A failed assertion in any trial
fails the run even when the next trial passes. Exit 1 means a quality or
validation failure and exit 2 reports a model service error. No model output
is substituted or retried. Live runs are opt-in so pull requests can run
the offline gates without model weights.
