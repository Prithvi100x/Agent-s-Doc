# ADR 0002: DBOS for durable runs

* Status: accepted
* Date: 2026-12

## Context

A long agent task that crashes should resume from its last finished step, without re-running finished tool calls
or paying for finished model calls again. Agent's Doc runs on one node and already has Postgres.

## Decision

Use **DBOS** (a Python library that checkpoints workflow steps in Postgres; MIT). A task is a DBOS workflow, and
each model call and tool call goes through `agentsdoc.durable.call(...)` as a step. It is an optional extra
(`pip install -e ".[durable]"`).

Rejected: **Temporal** (stronger guarantees and tooling, but its own server cluster: too heavy beside a model on a
laptop); **hand-written checkpoints** (replay semantics are easy to get subtly wrong).

## Consequences

* No new service: the checkpoints live in a `dbos` schema in the Agent's Doc database (SQLite in tests).
* Steps are at-least-once: the step in flight at the crash runs again, so tools should be idempotent.
* Verified with `kill -9` mid-task on Postgres and SQLite: every finished tool step ran exactly once
  (`docs/results/crash-resume.md`, sim model).
