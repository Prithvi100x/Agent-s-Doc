# ADR 0005: The detector reads Postgres rows, not Tempo

* Status: accepted
* Date: 2026-12

## Context

Traces go to Grafana Tempo for humans to read. The failure detector needs each finished run's status, checks,
cost, latency, tool errors and tool-output symptoms, and must link them to incidents, eval cases and chaos events.

## Decision

The SDK and gateway write the same facts the spans carry to Postgres (`runs`, `llm_calls`, `tool_calls`), and the
detector reads only those tables. Tempo is the viewer; Postgres is the system of record.

Rejected: **querying Tempo with TraceQL** for detection: no joins with incidents, cases or chaos events; harder to
unit-test and to replay a decision; Tempo's retention and search limits would decide what the detector can see;
and one more network dependency in the loop.

## Consequences

* Detection is a pure function of rows (`agentsdoc/detector/signals.py`), tested and replayable, on SQLite and Postgres.
* The data is written twice (span and row); the gateway does it in one transaction per call
  (`docs/results/loadtest.md`).
* Tempo can be swapped for another OTLP backend (for example Langfuse on a bigger machine) without touching the loop.
