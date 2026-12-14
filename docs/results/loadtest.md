# Gateway load test: added latency and breaking point

> **Where these numbers come from.** A 4-core x86_64 Linux sandbox (not the target MacBook Air M5), one
> machine running everything at once: the load generator, the gateway, the mock model server and Postgres 16
> (Docker). The model is the **sim** test double (or a mock provider that sleeps 300 ms), so these numbers measure
> the gateway's own cost, not model quality or real model speed. Rerun on the Mac with the commands at the end.

## Summary

| | before the fix | after the fix (1 worker) |
|---|---:|---:|
| added latency per call, p50 / p95 / p99 (concurrency 1) | 13.1 / 22.0 / 27.8 ms | **6.8 / 11.4 / 13.7 ms** |
| gateway's own time per call (its `agentsdoc_gateway_overhead_seconds` histogram, mean) | 12.9 ms | 6.2 ms |
| max throughput, sim model (no model latency) | ~65-80 req/s | ~120-135 req/s |
| with a 300 ms model: throughput at 32 concurrent calls | **3.1 req/s** (calls run one at a time) | **72 req/s** (direct to the model: 86-90) |
| with a 300 ms model: p95 at 8 concurrent calls | 2,622 ms | 365 ms (direct: 323 ms) |

**What the gateway adds:** about 7 ms per call at the median (11 ms p95, 14 ms p99) on top of a bare HTTP
model server. That is 2-3% of a 300 ms model call and well under 1% of a typical multi-second local model call.

**Where it broke, and why:** the gateway's chat handler is `async`, but it called the model provider with a
*blocking* HTTP client (and wrote to Postgres with a blocking driver) inside it. A blocking call inside an async
handler holds the event loop, so a single uvicorn worker served **one model call at a time**: with a 300 ms model,
throughput was stuck at 1/0.3 s = 3.1 req/s whatever the concurrency, and latency grew linearly with the queue
(p50 0.32 s at 1 caller, 2.6 s at 8, 20.6 s at 64). With real local models, where a call takes several seconds, a
second agent would have waited for the first agent's call to finish. The sim model (instant) hid this in every
earlier test.

**The fix (in `agentsdoc/gateway/app.py`, all tests pass):** run the model call and the DB write in the threadpool
(`await run_in_threadpool(...)`), write the `llm_calls` row and the router's `route_features` row in one
transaction (one commit instead of two), parse `routing.yaml` once per (immutable) config version instead of on
every call, and re-parse `models.yaml` only when the file changes. After it, the gateway tracks the direct model
calls up to ~32 concurrent calls (72 vs 86 req/s) and its added latency halved.

**Where it breaks now:** CPU. With no model latency a single worker tops out at ~120-135 req/s; each call costs
~7 ms of Python (JSON parsing of ~5 KB requests, routing features, the daily-budget lookup, one Postgres commit,
metrics). Past ~8 concurrent callers, requests queue: p95 is 116 ms at 8, 260 ms at 16, 2.2 s at 64, and at 128
concurrent callers 3 of 512 requests (0.6%) failed with connection errors. Four uvicorn workers raise the
ceiling to ~175-190 req/s on this box, which is then simply out of CPU (the load generator, Postgres and the
mock model share the same 4 cores). For one laptop running a few agents, each making a call every few seconds,
this is two orders of magnitude of headroom.

## Setup

* Corpus: 1,000 chat requests recorded from real agent runs (sim model): 561 from Fixit, 347 from Helpdesk and
  92 from the OpenAI-Agents-SDK Ledger agent. Real message histories with tool schemas; request bodies p50 4.8 KB,
  p95 8.6 KB, max 16.8 KB. Each request carries `X-Agentsdoc-Run-Id` (a fresh id per recorded run), `X-Agentsdoc-Version`
  (a registered config version, like SDK runs) and `X-Agentsdoc-Task-Type`; model `auto`, so every call is routed.
  On replay the agent header is `loadtest`, so the sim answers with its cheap generic policy: the test measures
  the gateway, not the Fixit sim's pytest subprocesses.
* Gateway: `uvicorn agentsdoc.gateway.app:app`, 1 worker (4 in the last table), Postgres 16.16 in Docker
  (`synchronous_commit=on`), tracing off (`AGENTSDOC_TRACING=0`; with tracing on, spans are batched to the OTLP
  collector off the request path).
* Baselines: (1) the sim model called in-process (no HTTP), (2) `loadtest/sim_server.py`, a bare FastAPI/uvicorn
  model server (same HTTP stack, same single worker, no routing/DB/metrics). "Added latency" = gateway minus (2).
* Model latency: for phase C the gateway runs with `AGENTSDOC_BACKEND=local` and `OLLAMA_URL` pointing at
  `sim_server.py` with `MOCK_LATENCY_S=0.3`, an upstream that answers in 300 ms and serves calls concurrently,
  like a hosted API or a GPU server.
* Load generator: `loadtest/loadgen.py`, asyncio + httpx, closed loop (each of `c` workers sends the next request
  when the previous one returns), 1,000 requests at concurrency 1, then 300 per level (150 in phase C; at least
  4 x c). Breaking point = error rate > 1% or p95 > 10x the p95 at concurrency 1.
* Why not Locust or k6: Locust brings ~25 packages (gevent, Flask, pyzmq) and monkey-patches the interpreter; k6
  is a separate binary that would need the corpus re-encoded. The asyncio generator needs nothing beyond httpx
  (already an Agent's Doc dependency) and records every latency exactly. `loadtest/locustfile.py` replays the same
  corpus for people who prefer Locust.

## Phase A: added latency, concurrency 1, 1,000 requests each

| target | p50 | p95 | p99 | mean | throughput |
|---|---:|---:|---:|---:|---:|
| sim model in-process (no HTTP) | 0.02 ms | 0.04 ms | 0.05 ms | 0.10 ms | - |
| bare HTTP model server | 1.58 ms | 2.50 ms | 3.22 ms | 1.72 ms | 581 req/s |
| gateway, before the fix | 14.80 ms | 24.29 ms | 31.41 ms | 15.88 ms | 63 req/s |
| gateway, after the fix | 8.34 ms | 13.90 ms | 16.87 ms | 9.06 ms | 110 req/s |
| **added by the gateway, before** | 13.13 ms | 21.98 ms | 27.79 ms | 14.06 ms | |
| **added by the gateway, after** | **6.76 ms** | **11.40 ms** | **13.65 ms** | **7.34 ms** | |

(The bare-server row is from the "after" run; the "before" run measured 1.67 / 2.31 / 3.62 ms.)

Where the gateway's time went, per call (`python -m loadtest.profile_steps`: each step on its own against the
same Postgres, 300 calls each; ranges are over three runs, some while other work shared the CPU):

| step | before | after |
|---|---:|---:|
| read and parse `models.yaml` | 2.0-3.9 ms (every call) | 0.01 ms (cached until the file changes) |
| parse `routing.yaml` of the run's config version | 1.4-2.2 ms (every call) | 0.00 ms (cached per version) |
| write `llm_calls` (own commit) + `route_features` (own commit) | 2.2-3.3 ms + 3.3 ms | 3.5-4.7 ms (one commit) |
| daily budget check (`guardrails.day_budget_block`, DB reads) | 1.4-1.9 ms | 1.4-1.9 ms (unchanged) |
| routing features + router | 0.07 ms | 0.07 ms |
| `X-Agentsdoc-Version` check, chaos lookup | < 0.01 ms (cached) | < 0.01 ms |

(Without a version header the gateway resolves the on-disk config instead, `versioning.sync_disk()`, which costs
3.5-5.0 ms per call; the SDK always sends one, so the corpus does too.)

## Phase B: ramp, sim model (no model latency)

| concurrency | before: req/s | p50 | p95 | p99 | after: req/s | p50 | p95 | p99 | errors after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 63 | 15.6 | 23.5 | 27.4 | 120 | 7.6 | 12.5 | 14.5 | 0/300 |
| 2 | 74 | 26.7 | 37.2 | 39.2 | 129 | 14.3 | 24.8 | 33.2 | 0/300 |
| 4 | 65 | 59.5 | 80.1 | 85.4 | 136 | 29.2 | 41.8 | 46.1 | 0/300 |
| 8 | 61 | 128.3 | 161.6 | 179.1 | 108 | 69.8 | 115.9 | 138.2 | 0/300 |
| 16 | 57 | 256.0 | 382.9 | 495.4 | 90 | 166.7 | 260.0 | 295.9 | 0/300 |
| 32 | 69 | 455.2 | 653.2 | 676.2 | 96 | 317.4 | 434.1 | 465.8 | 0/300 |
| 64 | 77 | 771.0 | 879.2 | 930.9 | 75 | 575.0 | 2,194.8 | 2,702.1 | 0/300 |
| 128 | 80 | 1,479.8 | 1,703.8 | 1,721.8 | 68 | 1,323.9 | 4,658.1 | 5,933.2 | 3/512 (ReadError) |

Latencies in ms. With no model latency the gateway is CPU-bound from concurrency 2: throughput stays flat and
latency is queueing (p95 passes 10x the single-caller p95 at 16 callers, before and after). After the fix the
event loop accepts more requests than the 40-thread pool and the 15-connection SQLAlchemy pool can serve, so
at 64+ callers the tail gets long (p95 2.2 s) and throughput falls (GIL contention between the loop and the
pool threads); at 128 callers 0.6% of requests failed with connection errors. Before the fix the loop
serialized everything, which kept the tail tight but the median high.

## Phase C: a 300 ms model, direct vs through the gateway (1 worker)

| concurrency | direct: req/s | p50 | p95 | gateway before: req/s | p50 | p95 | gateway after: req/s | p50 | p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.3 | 305 | 317 | 3.1 | 323 | 336 | 3.1 | 318 | 338 |
| 2 | 6.4 | 306 | 318 | **3.1** | 642 | 659 | 6.2 | 319 | 359 |
| 4 | 12.7 | 308 | 325 | **3.1** | 1,292 | 1,315 | 12.1 | 323 | 357 |
| 8 | 25.6 | 306 | 323 | **3.1** | 2,566 | 2,622 | 24.0 | 321 | 365 |
| 16 | 47.4 | 309 | 349 | **3.1** | 5,184 | 5,405 | 43.4 | 349 | 443 |
| 32 | 85.7 | 347 | 380 | **3.1** | 10,274 | 10,316 | 71.8 | 379 | 601 |
| 64 | 133.2 | 438 | 708 | **3.1** | 20,581 | 20,628 | 77.0 | 749 | 1,100 |

Latencies in ms; "direct" from the "after" run (the "before" run's direct numbers were within 5%). No errors in
any phase C run. Before the fix the gateway broke at 2 concurrent callers: throughput never rose above one call
per model latency. After it, the gateway follows the direct line until ~32 callers, then hits the same CPU
ceiling as phase B (~75 req/s with ~5 KB requests, on a box whose 4 cores also run the load generator, the mock
model and Postgres).

## More workers (after the fix, 4 uvicorn workers)

| | 1 worker | 4 workers |
|---|---:|---:|
| added latency p50 / p95 / p99, concurrency 1 | 6.8 / 11.4 / 13.7 ms | 7.7 / 12.6 / 15.9 ms |
| peak throughput, sim model | 136 req/s (c=4) | 189 req/s (c=4) |
| p95 at 16 callers, sim model | 260 ms | 277 ms |
| 300 ms model, 32 callers: req/s / p95 | 72 / 601 ms | 72 / 618 ms |

On this 4-core box four workers help only up to the point where the machine itself is saturated; on the Mac,
`uvicorn agentsdoc.gateway.app:app --workers 2` is a reasonable setting if several agents run at once. (The
`/metrics` overhead histogram is per worker, so it is not reported for the 4-worker run.)

## What was not changed, and why

* The DB write is still awaited before the response. Making it fire-and-forget would save ~3.5 ms per call but
  the SDK sums a run's cost from `llm_calls` as soon as the run ends, so the row must exist when the agent gets
  its answer; and a crash could lose rows.
* The daily-budget check (1.4-1.9 ms, DB reads on every call with a version header) belongs to the guardrails
  module; caching its spend total for a second or two would remove most of it.
* The provider client is still synchronous httpx in the threadpool (40 threads by default). Moving
  `agentsdoc.llm` to an async client would remove the thread hop and the pool limit; it is a larger change to a
  shared module.

## Rerun

```bash
docker run -d --name agentsdoc-loadtest-pg -p 127.0.0.1:5433:5432 -e POSTGRES_USER=agentsdoc \
  -e POSTGRES_PASSWORD=agentsdoc -e POSTGRES_DB=agentsdoc postgres:16.16-alpine
python -m loadtest.loadgen corpus --n 1000                 # ~4 min: records the request corpus
python -m loadtest.run_all --out loadtest/out/after.json   # phases A, B, C (~10 min)
python -m loadtest.run_all --workers 4 --out loadtest/out/after-w4.json
docker rm -f agentsdoc-loadtest-pg
```

On the Mac, also try the real path: `agentsdoc gateway` with Ollama, and
`python -m loadtest.loadgen ramp --url http://127.0.0.1:8787 --levels 1,2,4,8` while a few agents run.
Raw results of the three runs above (every number in this page): `docs/results/loadtest.json`.
