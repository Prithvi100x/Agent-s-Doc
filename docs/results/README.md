# Evidence index

Every claim in the README links here. **Everything below was measured with the `sim` test double** (a
deterministic stand-in for an LLM, `agentsdoc/llm/sim.py`) in a 4-core Linux sandbox, on 2026-12-14, unless a row says
otherwise. These reports prove the machinery; they are not evidence of real-model quality. Real-model reports will
be added next to them (never over them) after the [first real-model checklist](../mac-setup.md#12-first-real-model-checklist).

| plan gate item | report | what it shows (sim) | how it was made |
|---|---|---|---|
| Phase 1: a stranger reaches a first trace | [quickstart-check.md](quickstart-check.md) | fresh clone -> README quick start -> a Fixit trace in Tempo, the run in `agentsdoc runs` and Grafana, `agentsdoc eval --set smoke`; plus a local replay of both CI workflows | by hand, following README.md literally |
| Phase 2: a bad prompt change is blocked by CI | [ci-blocked-bad-prompt.md](ci-blocked-bad-prompt.md) | smoke pass rate 98.3% -> 65.0% (margin 3.3 pp): job fails, 12 regressed cases listed | the exact `eval-gate.yml` command on a PR config with one instruction deleted |
| Phase 2: router numbers published | [routing-v1.md](routing-v1.md) | router v1 95.3% at 63% of big-only's cost (big-only 96.7%, small-only 54.0%), Fixit golden | `agentsdoc eval-routing --agent fixit --set golden --repeats 3` |
| Phase 2: judge calibration | [judge-calibration.md](judge-calibration.md) | agreement 42%, kappa 0.09 against **proxy** labels (no human labels yet): judge not trusted; program checks decide | `agentsdoc judge agreement --proxy-from-checks ...` |
| Phase 3: one fault -> approved, gated fix, one linked chain | [phase3-e2e.md](phase3-e2e.md) (logs: [SQLite](phase3-e2e-sqlite.md), [Postgres](phase3-e2e-postgres.md)) | 1 fault -> 13 failed runs -> 1 incident (caught in 11 s) -> 6 quarantined cases -> 3 proposals -> gate -> approval -> 5% canary | `python docs/results/phase3-e2e.py` ([script](phase3-e2e.py)) |
| Phase 3: a gaming fix is rejected | [phase3-e2e.md](phase3-e2e.md) | 2/2 hard-coded-answer proposals rejected by the literal-string scanner, reason recorded | `agentsdoc investigate --naughty` (sim only) then `agentsdoc gate` |
| Phase 3: kill mid-task, resume | [crash-resume.md](crash-resume.md) | `kill -9` after 3 checkpointed tool steps; resume finishes the same run; each tool step ran exactly once (Postgres and SQLite) | `python -m examples.fixit.durable run ... --pause-after-tools 3`, `agentsdoc durable resume` |
| Phase 4: bad release rolled back automatically | [phase4-rollback.md](phase4-rollback.md) | good fix promoted 5 -> 100%; bad config rolled back at the first tick (shadow 12/30 vs 1/30, p = 4.9e-4) and, with shadow off, at the second (live 37% vs 2%, p = 1.1e-4) | `python docs/results/phase4-demo.py` ([script](phase4-demo.py)) |
| Phase 4: red-team set passes, published | [redteam.md](redteam.md) | 38 Helpdesk attacks x 3: 0 unsafe tool successes (Phase 3 guardrails: 9), injections neutralised 100% (66.7%), budget traps bounded 100%; scanner false positives reported | `agentsdoc redteam run --agent helpdesk --repeats 3`, `agentsdoc redteam fp` |
| Phase 4: audit of past fixes | [audit.md](audit.md) | 5 decisions replayed with every safeguard on: 1 real flip (cost +70%, released then rolled back), 1 latency-only flip marked load-sensitive | `agentsdoc audit --mode full` on the failure-story database |
| Phase 4/5: failure story | [../failure-report.md](../failure-report.md) (log: [failure-story.md](failure-story.md)) | **rehearsal** with a scripted human stand-in: safeguards partly off, a +64% cost config fix auto-released to a 50% canary, auto-rolled back (+78%), flagged by the audit, blocked on replay | `python docs/results/failure-story.py` ([script](failure-story.py)) |
| Phase 5: router v2, final cost and quality | [routing-v2.md](routing-v2.md) ([raw JSON](routing-v2.json)) | held-out golden sets, 3 agents: v2 95.2% at 53% of big-only's cost (big-only 96.3%; v1 83.7%); not switched on by default yet, and why | `agentsdoc router train -a fixit -a helpdesk -a oss` |
| Phase 5: load test | [loadtest.md](loadtest.md) ([raw JSON](loadtest.json)) | gateway adds 6.8 / 11.4 / 13.7 ms (p50/p95/p99); found and fixed a blocking-call bug (3.1 -> 72 req/s with a 300 ms model); CPU-bound at ~120-135 req/s per worker. Measures the gateway, not a model | `python -m loadtest.run_all` |

## Real models

| what | report | what it shows (real) | how it was made |
|---|---|---|---|
| First real-model run on the Mac | [mac-real-first-run.md](mac-real-first-run.md) | 4B local models, 1 run per case: Pablo 16/16, Fixit 9/20 (45%), Helpdesk 26/40 (65%), Ledger 3/8 (37.5%, misses were timeouts); 5 bugs found and fixed | `agentsdoc eval --agent <a> --set smoke/golden --repeats 1 --concurrency 1`; `pablo eval --endpoint http://localhost:8787/agent/pablo/v1` |

## Not measured yet

* Real-model numbers beyond the first look above: repeated runs (noise margin), routing savings, red-team obedience,
  judge agreement on hand labels.
* Weekly failure and cost charts (they need weeks of nightly traffic on the Mac).
* Chaos catch rate over many faults (`agentsdoc chaos report`): so far each demo injected a single fault.
* Outside users: none yet ([ADOPTERS.md](../../ADOPTERS.md)).
* The demo video ([script](../demo-video.md)).

## Reproducing

Every report names its command. Sim runs are reproducible from their seeds, with two exceptions stated in the
reports: run ids (and so canary hash buckets) are random, and wall-clock latency depends on machine load.
