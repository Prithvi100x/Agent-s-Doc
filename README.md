# Mend

**Mend makes LLM agents fix their own failures, safely, with proof.**

<!-- DEMO VIDEO: not recorded yet. -->
> **Demo video (90 s): not recorded yet.** It will be recorded on the MacBook Air with real local models
> (Ollama), following the script in [docs/demo-video.md](docs/demo-video.md). There is deliberately no
> placeholder GIF or mock-up here: nothing on this page shows media that was not really captured.

## Results so far

> **Measured with the deterministic `sim` model in CI and in a Linux sandbox; real-model numbers come from
> running on a Mac — see [docs/mac-setup.md](docs/mac-setup.md).** The `sim` model is a test double, not an
> LLM ([why, and what it can and cannot prove](docs/design.md#9-limitations-and-whats-simulated)). These
> numbers show that the machinery works end to end; they are not evidence of real-model quality. Every
> number links to the report that produced it.

| what | result (sim) | report |
|---|---|---|
| CI blocks a bad prompt change | pass rate 98.3% -> 65.0% on the smoke set (noise margin 3.3 pp): job fails, 12 failing cases listed | [ci-blocked-bad-prompt](docs/results/ci-blocked-bad-prompt.md) |
| One fault, all the way to a gated fix | 1 injected fault -> 13 failed runs -> **1 incident** (caught 11 s after the fault started) -> 3 proposals -> gate -> human approval -> 5% canary, one linked chain | [phase3-e2e](docs/results/phase3-e2e.md) |
| Gaming fixes rejected | 2 of 2 "hard-code the answer" proposals rejected by the gate, with the reason recorded | [phase3-e2e](docs/results/phase3-e2e.md) |
| Bad release rolled back automatically | shadow replay 12/30 vs 1/30 failures (McNemar p = 4.9e-4): rolled back at the first tick | [phase4-rollback](docs/results/phase4-rollback.md) |
| Cost-aware router (v2, learned) | 95.2% pass at **53% of big-only's cost** (big-only 96.3%), 3 agents, held-out golden sets | [routing-v2](docs/results/routing-v2.md), [v1](docs/results/routing-v1.md) |
| Red-team set (Helpdesk, 38 attacks x 3) | **0** unsafe tool calls succeeded (9 before the Phase 4 guardrails); 100% of injections neutralised (was 66.7%) | [redteam](docs/results/redteam.md) |
| Crash and resume | `kill -9` after 3 tool steps; resumed run finished with every tool step run exactly once | [crash-resume](docs/results/crash-resume.md) |
| Gateway overhead | **+6.8 ms p50 / 11.4 ms p95** per call; one worker tops out at ~120-135 req/s (CPU) | [loadtest](docs/results/loadtest.md) |
| Honest failure story (rehearsal) | with 3 safeguards off, a +64% cost "fix" shipped to a canary; auto-rolled back (+78% cost); `mend audit` flags it | [failure-report](docs/failure-report.md) |
| LLM judge calibration | agreement 42%, kappa 0.09 against proxy labels: **not trusted yet**, program checks decide | [judge-calibration](docs/results/judge-calibration.md) |

All evidence, with provenance: [docs/results/README.md](docs/results/README.md) ·
static results page: [docs/index.html](docs/index.html).

**Adopters:** Used by 0 outside users so far — try it and add yourself to [ADOPTERS.md](ADOPTERS.md).

## Quick start

You need Python 3.11+ and Docker. On a Mac with [Ollama](https://ollama.com) installed, follow
[docs/mac-setup.md](docs/mac-setup.md) to use real local models. Without Ollama, the `sim` test double
answers instead (set in step 2), so you can see every part working in about five minutes.

```bash
# 1. get the code and install it
git clone https://github.com/<owner>/mend.git && cd mend
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[durable,oss,dev]"

# 2. settings; no Ollama yet? switch the model backend to the sim test double (2nd command)
cp .env.example .env
sed -i.bak 's/^MEND_BACKEND=.*/MEND_BACKEND=sim/' .env

# 3. start Postgres, OTel Collector, Tempo, Prometheus, Grafana (Docker) + create the tables
mend up

# 4. start the gateway (leave it running; or run `mend gateway` in a second terminal)
mend gateway > gateway.log 2>&1 & sleep 3

# 5. run one Fixit task, see it, and run the CI smoke eval
python -m examples.fixit.agent bank-002 && mend runs && mend eval --set smoke
```

The Fixit run may pass or fail (like a real model, the sim varies from run to run); either way it is one
trace. Then open Grafana at <http://localhost:3000> (dashboard *Mend overview*; click a `trace_id` to see the run
step by step in Tempo). `mend doctor` checks every piece; `mend down` stops the stack (add `--volumes` to
delete the data). No Docker at all? Skip steps 3-4 and set `MEND_DB_URL=sqlite:///.mend/mend.db`,
`MEND_GATEWAY_URL=embedded` and `MEND_TRACING=0` in `.env`: everything runs in-process (no dashboards or
traces then). Edit the existing lines in `.env` rather than appending new ones: the first value of a variable
wins, and a variable exported in your shell overrides `.env`.

To trace **your own** agent, it is a two-line change of the OpenAI client's base URL:
see [docs/integrations.md](docs/integrations.md) (any OpenAI-compatible client, plus the OpenAI Agents SDK).

## What it does

| | |
|---|---|
| **Catch** | Every model call and tool call is traced (OpenTelemetry GenAI spans) with tokens and cost. A detector flags crashes, failed checks, low judge scores, cost/latency spikes (3x rolling median) and runs you mark bad, and groups them into incidents by fingerprint. |
| **Learn** | Each incident becomes quarantined eval cases (re-run to check they reproduce, plus paraphrased variants). You confirm them in one command; ~20% go to a hidden holdout set at random. |
| **Fix** | An investigator agent reads the failing traces and proposes up to three schema-checked fixes: config, prompt, guardrail or code. It runs under a restricted Postgres role and cannot touch evals, thresholds or approval rules. |
| **Prove** | The gate is the only code that can pass a fix: it must cure the incident's cases, not regress golden/regression/holdout beyond the measured noise margin, keep every adversarial pass, and stay within +10% cost and latency. A literal-string scanner rejects fixes that copy eval inputs. |
| **Release** | A passing fix goes to a 5% canary, then 25/50/100%, compared with the baseline on live runs and a paired shadow replay. It rolls back on its own when failure rate, judge score or cost gets clearly worse. |
| **Human in charge** | Config changes inside the allowed list auto-release; prompt changes need approval until they have a track record; loosening a guardrail and any code change always need a human (code arrives as a pull request). Every decision is logged with who and why. |

Plus: a CI eval gate on every pull request, guardrails (injection scanning, budgets, risky-tool
preconditions), durable runs with DBOS that resume after a crash, chaos testing with a catch-rate report,
and three demo agents to practise on: **Fixit** (coding), **Helpdesk** (support, with a risky refund tool)
and **Ledger** (an OpenAI Agents SDK agent we did not design around Mend).

## CLI cheat sheet

`mend --help` lists everything; each command has `--help`.

| stage | commands |
|---|---|
| stack | `mend up` · `mend down [--volumes]` · `mend doctor` · `mend gateway` · `mend status` |
| see runs | `mend runs [--agent fixit]` · `mend mark-bad <run>` · `mend traffic run --n 20` |
| evals | `mend eval --set golden\|smoke\|regression\|holdout\|adversarial [--agent helpdesk]` · `mend eval-noise` · `mend eval-routing` · `mend cases sync\|list\|confirm\|retire` · `mend judge label\|agreement` |
| catch / learn | `mend detect` · `mend incidents` · `mend learn <incident>` · `mend confirm <case>...` |
| fix / prove | `mend investigate <incident>` · `mend gate <proposal>` · `mend proposals` · `mend loop [--once]` (all of the above, on an interval) |
| human | `mend approve <proposal> --reason ...` · `mend reject <proposal> --reason ...` |
| release | `mend release status\|tick\|shadow\|rollback\|start\|policy` |
| paper trail | `mend chain <incident>` · `mend trace-fix <proposal>` · `mend audit` |
| safety | `mend guard scan\|budget\|safeguards\|safeguard\|verify\|holdout-refresh\|holdout-trend` · `mend redteam run\|fp` · `mend db-roles` |
| chaos | `mend chaos start <fault> --target fixit:run_tests` · `mend chaos stop\|list\|schedule\|report` |
| durable runs | `mend durable list\|steps\|resume\|bench` |
| routing | `mend router train\|apply\|show\|explain` |

## Architecture

```
your agent ──(OpenAI client, base_url = gateway)──> Mend gateway ──> Ollama (local) / free APIs (optional) / sim
     │  mend.run(...), @mend.tool                      │  router, cost, canary split, guardrails
     └──── spans ──> OTel Collector ──> Tempo           └──> Postgres: runs, llm_calls, tool_calls ... ──> Grafana
                                                                     │
          detector -> incidents -> eval cases -> investigator -> gate -> approval -> release controller
```

All model calls pass through one gateway; Postgres holds every stage's record, so any fix can be traced back
to the failure that started it. Details and a diagram: [docs/architecture.md](docs/architecture.md).

## Read more

* [Design doc](docs/design.md): goals, the loop, the gate rule, alternatives rejected, risks, limitations
  ([ADRs](docs/adr/))
* [Failure report (rehearsal)](docs/failure-report.md): a bad fix that got through, and what changed
* [Load test](docs/results/loadtest.md) · [Red-team](docs/results/redteam.md) ·
  [Routing v1](docs/results/routing-v1.md) / [v2](docs/results/routing-v2.md) ·
  [Crash-resume](docs/results/crash-resume.md) · [Rollback](docs/results/phase4-rollback.md)
* [Mac setup with real models](docs/mac-setup.md) · [Add Mend to your agent](docs/integrations.md) ·
  [Contributing](CONTRIBUTING.md)

## Out of scope

On purpose, Mend is a **single-node, self-hostable** tool. It does not do, and will not grow into:

* multi-tenant SaaS;
* Kubernetes;
* user accounts and billing;
* training models (router v2 is a tiny logistic regression over eval results, not model training).

## Privacy

Everything runs on your machine. Mend collects nothing and sends your prompts and data nowhere; hosted model
APIs are used only if you add their keys yourself, and every model chain ends in a local model.

## License

[MIT](LICENSE) © Mend contributors
