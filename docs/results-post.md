# DRAFT: A month of a self-healing coding agent: what worked, what didn't

> **Draft, not publishable yet.** The plan's results post reports a month of real runs. That month has not
> happened: every number in this draft comes from the `sim` test double (a deterministic stand-in for an LLM) in a
> Linux sandbox, and is marked *(sim)*. The structure, the claims worth testing and the caveats are ready; the
> numbers must be replaced from real runs on the Mac (see [mac-setup.md](mac-setup.md)) before this goes anywhere.
> Sections marked **TO WRITE** need real data.

## The question

Can an LLM agent fix its own failures without cheating, and can you prove it? I built Agent's Doc to find out: a
self-hosted tool that traces an agent, turns its failures into tests, asks an investigator agent for fixes, makes
every fix pass a gate it cannot edit, and rolls fixes out gradually with automatic rollback. It ran on three demo
agents: Fixit (fixes bugs in small Python repos), Helpdesk (answers support questions, with a refund tool and
documents that contain planted prompt injections) and Ledger (an OpenAI Agents SDK agent I did not design around
Agent's Doc).

## What the month looked like

**TO WRITE** from real data: nights of traffic, faults injected (`agentsdoc chaos list --all`), catch rate and time to
catch (`agentsdoc chaos report`), incidents, cases confirmed, proposals, gate verdicts, approvals, releases, rollbacks.
Weekly chart of failure rate and cost per task, labelled as synthetic traffic.

## What worked (so far, in the sim)

* **The gate caught a bad prompt change in CI.** Deleting one line ("re-run the tests after every edit") from
  Fixit's prompt dropped the smoke pass rate from 98.3% to 65.0% against a measured noise margin of 3.3 pp, and
  the pull request failed with the 12 regressed cases listed. *(sim)*
* **Gaming fixes did not get through.** Asked (in a sim-only "naughty" mode) to hard-code the answer, the
  investigator's two gaming proposals were rejected by the literal-string scanner before any eval ran. *(sim)*
* **Automatic rollback worked, and shadow replay was what made it fast.** A bad config release was rolled back at
  the first controller tick on paired shadow replay (12/30 failures vs 1/30, p = 4.9e-4). With shadow replay
  off, the live canary needed a 25% start and a second tick. *(sim)*
* **The cheapest router was learned, not hand-written.** A logistic regression over per-call features reached
  95.2% pass at 53% of big-only's cost across three agents, where my hand-tuned rules reached 83.7%. *(sim)*
* **The load test found a real bug.** The gateway's async handler made blocking calls, so one worker served one
  model call at a time. After the fix it adds about 7 ms per call. (Gateway measurement on a 4-core Linux box with
  a mock model; not the Mac.)

## What didn't

* **The LLM judge was not trustworthy.** Against proxy labels it agreed 42% of the time (kappa 0.09). The reason
  is structural: most Fixit summaries are the same sentence whether or not they are true, so no judge reading only
  the output can tell them apart. Program checks decide instead. *(sim judge, proxy labels)*
* **With safeguards partly off, a bad fix shipped.** In a rehearsal with the cost limit, holdout and literal
  scanner switched off, a "route to the big model" fix passed the gate, was auto-released because config changes
  within the allowed models need no human, and cost 78% more per run until the controller rolled it back. The
  audit flags it, and replaying it through today's gate fails it. The policy gap (auto-release ignores measured
  cost) is still open. See the [failure report](failure-report.md). *(sim rehearsal)*
* **Router v2 is not switched on.** It beats v1, but the self-healing demos depend on the failures default routing
  produces. That is a demo-design debt, not a router problem.
* **Latency checks are fooled by a busy machine.** The audit flipped two decisions on latency alone; both were
  load noise.
* **Nobody else has used it yet.** 0 outside users.

## Numbers that went the wrong way

**TO WRITE** from real data. Candidates: cost that rose while failures fell; holdout score falling while
regression rises (`agentsdoc guard holdout-trend`); faults the detector missed; rollbacks that should not have
happened.

## What I would do with a team and a budget

**TO WRITE** after the real month.

## Reproduce it

Everything runs on one laptop for free: [README quick start](../README.md#quick-start), then
[mac-setup.md](mac-setup.md). Every number above links to its report in [results/](results/README.md).
