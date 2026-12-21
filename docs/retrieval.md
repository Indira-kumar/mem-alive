# Filtering a shortlist

Use plain `Memory.recall` for fast word matching or cosine similarity. For a
specific question, several hits can be on topic while only one supplies the
answer. The optional `relevance_filter` can remove those extra hits or
return no hits at all. It cannot recover anything below the threshold or
outside the first `top_k` matches.

From the repository root, run `python -m pip install './packages/mem-alive[ollama]'`.
Pull `embeddinggemma` and `qwen3:4b` in Ollama. No conversation storage or
agent dependencies are needed.

```python
import asyncio
from mem_alive import LocalEmbeddingProvider, Memory
from mem_alive.inference import JSONInferenceProvider

async def main():
    async with LocalEmbeddingProvider() as embeddings, JSONInferenceProvider("qwen3:4b") as judge:
        memory = Memory(embeddings)
        await memory.remember("semantic", "shop", "The API service uses PostgreSQL.")
        await memory.remember("semantic", "shop", "The job queue uses Redis.")
        await memory.remember("semantic", "shop", "Analytics exports to BigQuery.")
        hits = await memory.recall(
            "shop", "Which stores back API traffic and background work?",
            relevance_filter=judge.relevance_filter,
        )
        print([hit.content for hit in hits])

asyncio.run(main())
```

The filter makes one additional model call for a nonempty shortlist. The
provider receives the extracted query and the ranked texts, without IDs,
metadata, vectors or namespace labels. Use an endpoint suitable for the
content. The model proposes a short answer and cites sources. The client
discards generated text and keeps only cited records in their original
order with unchanged scores. An unknown answer yields no hits. Invalid
responses and provider errors propagate.

This adds latency and can discard useful evidence. Prefer unfiltered
recall for broad discovery. Test your own questions, especially incomplete
or conflicting notes. The JSON provider accepts up to 100 candidates of
up to 16,000 characters each. Keep the total within your model's context
window. A custom async function can implement the same filter without a
model. It receives `(query: str, texts: list[str])` and must return a
`list[bool]` with one decision per text.

## Reproduce the comparison

From a checkout with the package and the Ollama extra installed, run each
mode separately. Lexical mode also works with the base package alone.

```sh
python -m evals.retrieval_client --mode lexical
python -m evals.retrieval_client --mode vector
python -m evals.retrieval_client --mode filtered > results.json
python -m evals.retrieval results.json
```

The [adapter](../evals/retrieval_client.py) seeds fresh in-memory SQLite
databases, one per [case](../evals/retrieval_cases.json). It uses an exact
user/project namespace, without parent-scope fallback, and removes records
already marked superseded before querying. This isolates retrieval from
correction handling. The query uses the default threshold of 0.3 and
`top_k` of 5. Each report includes the original IDs, recall latency and a
whitespace word count as a proxy for context tokens. The process exits
with status 1 when a required hit is missing or an extra hit appears.

| Mode | Cases passed | Extra hits | Words returned |
| --- | ---: | ---: | ---: |
| Lexical | 1/7 | 1 | 25 |
| EmbeddingGemma | 4/7 | 3 | 80 |
| EmbeddingGemma with Qwen filtering | 7/7 | 0 | 57 |

Local trials on 2026-12-21 with Ollama 0.30.11, `embeddinggemma` (85462619ee72)
and `qwen3:4b` (359d7dd4bcda), temperature 0, thinking off. Both vector
modes found all seven required records. The filter removed a test path,
an unrelated analytics store and a note saying a requested number was
unavailable in all three filtered trials. The seven paraphrase-heavy cases
guided development. In separate exploratory tests, the filter dropped a
terse pickup location and a price in conflicting delivery notes. Use a
separate corpus to estimate accuracy on new questions.

On this machine, median per-query latency was 94 ms with embeddings alone
and 457–518 ms in two warm filtered runs. With another inference workload
active, the filtered median rose to 11.9 s. Measure your own latency before
enabling the filter on an interactive path.
