# ADR 0006: Grafana Tempo for trace storage on a 16 GB laptop

* Status: accepted
* Date: 2026-12

## Context

Traces must be stored and viewable step by step, on the same 16 GB laptop as a local model, for free.

## Decision

OpenTelemetry Collector -> **Grafana Tempo** (768 MB memory cap), viewed in Grafana next to the Postgres and
Prometheus panels. Spans follow the OpenTelemetry GenAI conventions (pinned to 1.37.0) plus `agentsdoc.cost.usd`.

Rejected: **self-hosted Langfuse** (needs Postgres, Redis, ClickHouse, blob storage and two app containers: too
much beside a model on 16 GB; a good later option on a bigger machine); **building a trace store** (no value
added); **paid SaaS** (not free, not self-hosted, and users' prompts would leave their machine).

## Consequences

* The whole compose stack fits in about 2.4 GB.
* Tempo is a viewer, not a query engine for the loop (ADR 0005).
