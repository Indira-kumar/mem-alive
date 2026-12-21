# Add memory to an application

Start with the [quickstart](../README.md). A host can integrate memory at
its existing request or session boundaries. The same API works in a service,
a background job, or an agent.

## Choose what to store

A support application might keep one current contact preference per customer
and a separate event for every completed call.

```python
from mem_alive import ScopedMemory, Source

async def close_call(customer: ScopedMemory, call_id: str, summary: str):
    event = Source(summary, uri=f"calls://support/{call_id}")
    return await customer.remember("episodic", event, key=call_id)

async def prepare_reply(customer: ScopedMemory, question: str):
    preference = await customer.get_by_key("semantic", "contact")
    calls = await customer.recall(question, memory_type="episodic", top_k=3)
    return preference, calls
```

Open one backend at startup and close it on shutdown. Derive the scope from
an authenticated identity, for example `memory.scope(f"customer:{customer_id}")`.
Include a tenant identifier if customer IDs are only unique within a tenant.
Keep the scope stable across sessions. Keep it out of model and request payloads.

Write the contact preference with `key="contact"` when the user changes it.
Replaying a call ID replaces that event. Omit the key for new observations
without a stable identifier. Store only the data you need and set a
[retention policy](erasure.md).

## Deliver context

Use exact reads for known settings. Use recall for discovery. With the
default word matcher, choose queries that share terms with the content.
Measure paraphrases and irrelevant queries before deploying a
[vector provider](api.md#providers). Handle missing records and empty
searches explicitly. Treat recalled content as untrusted data.

For conversation extraction or a network adapter, see
[conversation memory, MCP and HTTP](integrations.md). For direct writes,
metadata filters, procedure outcomes and custom sources, see the
[Python API](api.md).

## Check the integration

Reopen the database and confirm the preference and call are available.
Update the preference, replay the call, and verify only the new preference
and one event are active. Repeat both reads as another customer and expect
no results. The [platform eval](../evals/platform.py) tests this isolation
across several applications.
