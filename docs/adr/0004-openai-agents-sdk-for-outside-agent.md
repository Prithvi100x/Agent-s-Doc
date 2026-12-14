# ADR 0004: The OpenAI Agents SDK is the one supported agent framework

* Status: accepted
* Date: 2026-12

## Context

Agent's Doc needs to prove its SDK works on an agent it did not design, and outside users need drop-in support for at
least one popular framework. The plan says to pick one, not to cover all.

## Decision

Support any OpenAI-compatible client with a base-URL change, plus the **OpenAI Agents SDK** (`openai-agents`, MIT)
directly. The example agent "Ledger" (`examples/oss_agent/`) is written the way the framework's own examples are,
then wrapped with `agentsdoc.run` and `@agentsdoc.tool`. It is an optional extra (`.[oss]`).

Rejected: **LangGraph + LangChain-OpenAI** (~20 packages including LangSmith); **smolagents** (pulls in Hugging
Face Hub). The Agents SDK added 16 packages, mostly `mcp`, and already speaks the OpenAI chat format.

## Consequences

* The integration is the base-URL change plus three lines (`docs/integrations.md`).
* The SDK's own tracing uploads to OpenAI, so the example turns it off (`set_tracing_disabled(True)`); Agent's Doc traces
  locally instead.
* Streaming is not supported by the gateway yet, so Agents SDK streaming runs are not either.
