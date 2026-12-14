# ADR 0008: Our own asyncio load generator instead of Locust or k6

* Status: accepted
* Date: 2026-12

## Context

The plan asks for a load test of the gateway: replay 1,000 recorded tasks, report the latency the platform adds
per call, and find where it breaks.

## Decision

`loadtest/loadgen.py`: an asyncio + httpx generator (httpx is already an Agent's Doc dependency) that replays a corpus of
~1,000 chat requests captured from demo-agent runs (Fixit, Helpdesk, Ledger; sim model) at fixed concurrency levels and records every latency exactly.
`loadtest/locustfile.py` replays the same corpus for people who prefer Locust.

Rejected: **Locust** as the primary tool (~25 packages including gevent, Flask and pyzmq, and it monkey-patches the
interpreter); **k6** (a separate Go binary, and the corpus would need re-encoding for JavaScript).

## Consequences

* No new dependency; the test runs in the project venv on the Mac.
* It found a real bug: blocking calls inside the async handler made one gateway worker serve one model call at a
  time (3.1 req/s with a 300 ms model). After the fix: 72 req/s, +6.8 ms p50 added latency
  (`docs/results/loadtest.md`).
