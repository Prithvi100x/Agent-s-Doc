# Resume bullets (templates: no number goes in until it is measured on real runs)

The plan's rule: **never put in a number you have not measured.** Every `[N]`, `[X]`, `[Y]` below stays a placeholder
until the command next to it has been run on the Mac with real models (or with real outside users), and the bullet
then links to the report it came from. Sim numbers from `docs/results/` are **not** to be used here: they show the
machinery works, not what it achieved.

| bullet (plan's shape) | where the real number comes from | sim status today (do not quote) |
|---|---|---|
| Built Agent's Doc, an open-source reliability platform for LLM agents (OpenTelemetry tracing, CI eval gates, canary releases, durable execution); adopted by **[N]** external users. | Rows in [ADOPTERS.md](../ADOPTERS.md) from people who ran it on their own agents for 2+ weeks. | 0 adopters. Write "adopted by [N]" only when N >= 1; otherwise drop the clause. |
| Designed a self-healing loop that turned **[N]** agent failures into regression tests and shipped **[N]** automated fixes, cutting agent failure rate from **[X]%** to **[Y]%** over **[N]** weeks. | Cases: `select count(*) from eval_cases where "set" in ('regression','holdout') and status = 'active' and variant_of is null` (or `agentsdoc cases list`). Fixes: `select count(*) from releases where status = 'promoted' and proposal_id is not null`. Failure rate per week for `source in ('real','traffic')`: Grafana *Agent's Doc overview* / `agentsdoc status --hours 168`, week 1 vs week N. Keep the chart (labelled synthetic traffic) and link it. | Only single-fault demos so far ([phase3-e2e](results/phase3-e2e.md), [phase4-rollback](results/phase4-rollback.md)). |
| Cut LLM cost per task by **[X]%** at equal eval quality with a cost-aware model router. | `agentsdoc eval-routing --agent fixit --set golden --repeats 3` and `agentsdoc router train -a fixit -a helpdesk -a oss` on real models; X = 1 - (router cost / big-only cost), only if the pass-rate CIs overlap. Report: a new `docs/results/routing-real.md`. | Sim: v2 at 53% of big-only's cost ([routing-v2](results/routing-v2.md)). Not a real number. |
| Prevented eval gaming with holdout sets, privilege separation and diff scanning; documented a real false-approval incident and its fix. | The real failure report (template in [failure-report.md](failure-report.md)), from weeks of loop runs with safeguards partly off, then `agentsdoc audit`. | Only a rehearsal exists. Until the real one is written, say "rehearsed", not "documented a real ... incident". |
| Load-tested the gateway at **[N]** requests/sec with **[X]** ms added latency at p95. | On the Mac: `python -m loadtest.run_all --out loadtest/out/mac.json` (and the real-model ramp in [loadtest.md](results/loadtest.md) "Rerun"). N = peak req/s with errors at 0; X = added p95 at concurrency 1. | Sandbox (sim/mock model, 4-core Linux): 11.4 ms added p95, ~120-135 req/s per worker ([loadtest](results/loadtest.md)). These are real measurements of the gateway on that box, but not the target machine; if used, say "on a 4-core Linux box with a mock model". |

Extra bullets worth having once measured:

* Caught **[N]%** of injected faults within **[X]** minutes (median), from `agentsdoc chaos report` after several weeks of
  nightly chaos.
* Red-team: **[N]** attacks, **0** unsafe tool calls, **[X]%** injections neutralised with real models, from
  `agentsdoc redteam run --agent helpdesk --repeats 3` on the Mac.
