<div align="center">

# 🩺 Agent's Doc

### A doctor for AI agents: it notices when they break, finds a fix, proves the fix works, and ships it safely.

[![CI](https://github.com/Prithvi100x/Agent-s-Doc/actions/workflows/ci.yml/badge.svg)](https://github.com/Prithvi100x/Agent-s-Doc/actions/workflows/ci.yml)
[![Eval gate](https://github.com/Prithvi100x/Agent-s-Doc/actions/workflows/eval-gate.yml/badge.svg?event=pull_request)](https://github.com/Prithvi100x/Agent-s-Doc/actions/workflows/eval-gate.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Runs locally](https://img.shields.io/badge/runs-100%25%20local-6f42c1)
![OpenTelemetry](https://img.shields.io/badge/traces-OpenTelemetry-f5a800?logo=opentelemetry&logoColor=white)

[How it works](#-how-it-works) · [Results](#-results-so-far) · [Quick start](#-quick-start) ·
[Architecture](#%EF%B8%8F-architecture) · [Design doc](docs/design.md) · [Live results page](https://prithvi100x.github.io/Agent-s-Doc/)

</div>

---

## 💡 In 20 seconds

LLM agents fail in production all the time: a tool returns junk, a prompt change makes things worse, costs
spike. Usually a human notices days later and guesses at a fix.

**Agent's Doc closes that loop by itself, with a human still in charge:**

1. **Catch** – it watches every model call and tool call, and spots failures as they happen.
2. **Learn** – it turns each failure into a test case, so the same bug can never sneak back.
3. **Fix** – an investigator agent reads the failing traces and proposes up to three fixes.
4. **Prove** – a strict gate only accepts a fix that cures the failure *without* breaking anything else or
   costing more than 10% extra. Fixes that "cheat" by hard-coding answers are rejected.
5. **Ship safely** – the fix goes out to 5% of traffic first, then 25 → 50 → 100%, and rolls itself back if
   things get worse.

Every step leaves a paper trail, so you can trace any fix back to the failure that started it.

## 🔁 How it works

```mermaid
flowchart LR
    A["🤖 Your agent"] -->|every call| B["🔭 Catch<br/>traces + detector"]
    B -->|incident| C["🧪 Learn<br/>new test cases"]
    C --> D["🔧 Fix<br/>investigator proposes"]
    D --> E{"🛡️ Prove<br/>eval gate"}
    E -->|fails| X["❌ rejected<br/>(reason logged)"]
    E -->|passes| H{"🧑 Human<br/>approval"}
    H --> F["🚦 Ship<br/>5% → 25% → 100%"]
    F -->|worse?| R["↩️ auto-rollback"]
    F -->|better| A
```

## 📊 Results so far

> [!IMPORTANT]
> **All numbers in this table come from the `sim` model**, a deterministic test double used in CI, **not a real LLM**.
> They prove the machinery works end to end; they are **not** evidence of real-model quality.
> Real-model numbers from local [Ollama](https://ollama.com) models are in the next section ([setup guide](docs/mac-setup.md)).
> Every number links to the report that produced it. [Why sim, and what it can and cannot prove →](docs/design.md#9-limitations-and-whats-simulated)

| what | result (sim) | report |
|---|---|---|
| CI blocks a bad prompt change | pass rate 98.3% → 65.0% on the smoke set (noise margin 3.3 pp): job fails, 12 failing cases listed | [ci-blocked-bad-prompt](docs/results/ci-blocked-bad-prompt.md) |
| One fault, all the way to a gated fix | 1 injected fault → 13 failed runs → **1 incident** (caught 11 s after the fault started) → 3 proposals → gate → human approval → 5% canary, one linked chain | [phase3-e2e](docs/results/phase3-e2e.md) |
| Cheating fixes rejected | 2 of 2 "hard-code the answer" proposals rejected by the gate, with the reason recorded | [phase3-e2e](docs/results/phase3-e2e.md) |
| Bad release rolled back automatically | shadow replay 12/30 vs 1/30 failures (McNemar p = 4.9e-4): rolled back at the first tick | [phase4-rollback](docs/results/phase4-rollback.md) |
| Cost-aware router (learned) | 95.2% pass at **53% of big-model-only cost** (big-only: 96.3%), 3 agents, held-out sets | [routing-v2](docs/results/routing-v2.md), [v1](docs/results/routing-v1.md) |
| Red-team (Helpdesk, 38 attacks × 3) | **0** unsafe tool calls succeeded (9 before guardrails). In-sample injections 100% neutralised; on a fresh held-out set the injection heuristic catches only **9/20 (45%)**, and the misses still hit the tool guardrails | [redteam](docs/results/redteam.md) |
| Crash and resume | `kill -9` after 3 tool steps; resumed run finished with every tool step run exactly once | [crash-resume](docs/results/crash-resume.md) |
| Gateway overhead | **+6.8 ms p50 / 11.4 ms p95** per call; one worker tops out at ~120-135 req/s | [loadtest](docs/results/loadtest.md) |
| Honest failure story (rehearsal) | with 3 safeguards switched off, a +64% cost "fix" reached a canary; auto-rolled back; `agentsdoc audit` flags it | [failure-report](docs/failure-report.md) |
| LLM judge calibration | agreement 42%, kappa 0.09: **not trusted yet**, so program checks decide | [judge-calibration](docs/results/judge-calibration.md) |

### 🖥️ First real-model run (MacBook Air M5, 16 GB, local 4B models)

> [!NOTE]
> **Real models, not sim.** `qwen3:4b` for the agents and `gemma3:4b` as the judge, both through Ollama, with no
> API keys. One run per case, so the intervals are wide: this is a first look, not a benchmark.
> [Full report →](docs/results/mac-real-first-run.md)

| agent | passed | pass rate (95% CI) | time per task |
|---|---|---|---|
| Pablo (an outside coding agent, unchanged, through the gateway) | 16/16 built-in tasks | 100% | 13 s |
| Fixit | 9/20 smoke | 45% (26-66%) | 6.2 min |
| Helpdesk | 26/40 golden | 65% (50-78%) | 1.7 min |
| Ledger | 3/8 golden | 37.5% (14-69%); all 5 misses were timeouts on a hot laptop | 2.6 min |

The first real run also found 5 bugs the sim could not show (the Ollama app's 256k context, one slow answer failing
every run, no streaming for outside agents, a macOS path bug in the gate, tests reading `.env`); all are fixed.

All evidence, with provenance: [docs/results/](docs/results/README.md) · static results page: [docs/index.html](docs/index.html).

## 🎬 Demo

**Video: not recorded yet.** It will be filmed with real local models, following
[this script](docs/demo-video.md). There is deliberately no mock-up here: nothing on this page shows media that
was not really captured.

Until then, here is one real run of the full loop, start to finish (sim model,
[full log](docs/results/phase3-e2e-sqlite.md)):

| step | what happened |
|---|---|
| 💥 break it | `agentsdoc chaos start truncate_output --target fixit:run_tests` cuts off the coding agent's test output |
| 🔭 catch | 24 tasks ran, 13 failed. The detector grouped them into **1 incident**: *"false success after truncated run_tests output"*, 11 s after the fault began |
| 🧪 learn | 3 failing runs became test cases, each re-run to confirm the bug reproduces, plus 3 paraphrased variants |
| 🔧 fix | the investigator proposed 3 fixes: a prompt rule, a code patch, and "always use the big model" |
| 🛡️ prove | prompt rule **passed** · code patch **passed** (holdout 0% → 83%) · big model **failed** (cost +74%, over the 10% limit) · 2 cheating fixes **rejected** before any test ran |
| 🧑 approve | a human approved the prompt fix with a written reason |
| 🚦 ship | release started at a **5% canary**; `agentsdoc chain` links fault → runs → incident → cases → proposals → verdicts → approval → release |

## 🚀 Quick start

You need **Python 3.11+** and **Docker**. No Ollama yet? The `sim` test double answers instead, so you can see
every part working in about five minutes. For real local models, follow [docs/mac-setup.md](docs/mac-setup.md).

```bash
# 1. get the code and install it
git clone https://github.com/Prithvi100x/Agent-s-Doc.git agents-doc && cd agents-doc
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[durable,oss,dev]"

# 2. settings; no Ollama yet? switch the model backend to the sim test double (2nd command)
cp .env.example .env
sed -i.bak 's/^AGENTSDOC_BACKEND=.*/AGENTSDOC_BACKEND=sim/' .env

# 3. start Postgres, OTel Collector, Tempo, Prometheus, Grafana (Docker) + create the tables
agentsdoc up

# 4. start the gateway (leave it running; or run `agentsdoc gateway` in a second terminal)
agentsdoc gateway > gateway.log 2>&1 & sleep 3

# 5. run one coding task, see it, and run the CI smoke eval
python -m examples.fixit.agent bank-002 && agentsdoc runs && agentsdoc eval --set smoke
```

Then open Grafana at <http://localhost:3000> (dashboard *Agent's Doc overview*; click a `trace_id` to see the
run step by step). `agentsdoc doctor` checks every piece; `agentsdoc down` stops the stack (add `--volumes` to
delete the data).

<details>
<summary><b>No Docker?</b> Run everything in-process</summary>

Skip steps 3-4 and set these in `.env` (edit the existing lines rather than appending: the first value of a
variable wins, and a variable exported in your shell overrides `.env`):

```
AGENTSDOC_DB_URL=sqlite:///.agentsdoc/agentsdoc.db
AGENTSDOC_GATEWAY_URL=embedded
AGENTSDOC_TRACING=0
```

You get no dashboards or traces this way, but the whole loop runs. The Fixit run may pass or fail (like a real
model, the sim varies from run to run); either way it is one trace.
</details>

**Use it on your own agent:** it is a two-line change of the OpenAI client's base URL. See
[docs/integrations.md](docs/integrations.md) (any OpenAI-compatible client, plus the OpenAI Agents SDK).

## 🧩 What it does

| | |
|---|---|
| 🔭 **Catch** | Every model call and tool call is traced (OpenTelemetry GenAI spans) with tokens and cost. A detector flags crashes, failed checks, low judge scores, cost/latency spikes (3× rolling median) and runs you mark bad, and groups them into incidents by fingerprint. |
| 🧪 **Learn** | Each incident becomes quarantined eval cases (re-run to check they reproduce, plus paraphrased variants). You confirm them in one command; ~20% go to a hidden holdout set at random. |
| 🔧 **Fix** | An investigator agent reads the failing traces and proposes up to three schema-checked fixes: config, prompt, guardrail or code. On Postgres it can run under a restricted database role that cannot touch evals, thresholds or approval rules (`agentsdoc db-roles`; `agentsdoc doctor` warns when it is not set up). |
| 🛡️ **Prove** | The gate is the only code that can pass a fix: it must cure the incident's cases, not regress golden/regression/holdout sets beyond the measured noise margin, keep every adversarial pass, and stay within +10% cost and latency. A literal-string scanner rejects fixes that copy eval inputs. |
| 🚦 **Release** | A passing fix goes to a 5% canary, then 25/50/100%, compared with the baseline on live runs and a paired shadow replay. It rolls back on its own when failure rate, judge score or cost gets clearly worse. |
| 🧑 **Human in charge** | Config changes inside the allowed list auto-release; prompt changes need approval until they have a track record; loosening a guardrail and any code change always need a human (code arrives as a pull request). Every decision is logged with who and why. |

**Also included:** a CI eval gate on every pull request · guardrails (injection scanning, budgets, risky-tool
preconditions) · crash-proof durable runs with DBOS · chaos testing with a catch-rate report · a learned
cost-aware model router · three demo agents to practise on: **Fixit** (coding), **Helpdesk** (support, with a
risky refund tool) and **Ledger** (an OpenAI Agents SDK agent not designed around Agent's Doc).

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph agent["Your agent"]
        A["agent loop<br/>agentsdoc.run(...)"] --> T["@agentsdoc.tool<br/>guardrails · budgets · chaos"]
    end
    A -->|"OpenAI client<br/>base_url = gateway"| GW["Agent's Doc gateway<br/>router · cost · canary split"]
    GW --> OL["Ollama (local)"]
    GW -.-> API["free APIs (optional)"]
    GW -.-> SIM["sim (CI / tests)"]
    A -- spans --> OC["OTel Collector"] --> TE["Tempo"]
    GW -- spans --> OC
    A -- rows --> PG[("Postgres<br/>every stage's record")]
    GW -- rows --> PG
    PG --> GF["Grafana"]
    TE --> GF
    PG --> LOOP["self-healing loop<br/>detect → learn → investigate → gate → approve → release"]
    LOOP -->|active release| GW
```

All model calls pass through one gateway, and Postgres holds every stage's record, so any fix can be traced back
to the failure that started it. Full diagram and component table: [docs/architecture.md](docs/architecture.md).

**Built with:** Python · FastAPI · SQLAlchemy · Postgres / SQLite · OpenTelemetry · Tempo · Prometheus · Grafana ·
DBOS · Ollama · OpenAI Agents SDK · Typer · Docker Compose · GitHub Actions

<details>
<summary><b>⌨️ CLI cheat sheet</b></summary>

`agentsdoc --help` lists everything; each command has `--help`.

| stage | commands |
|---|---|
| stack | `agentsdoc up` · `agentsdoc down [--volumes]` · `agentsdoc doctor` · `agentsdoc gateway` · `agentsdoc status` |
| see runs | `agentsdoc runs [--agent fixit]` · `agentsdoc mark-bad <run>` · `agentsdoc traffic run --n 20` |
| evals | `agentsdoc eval --set golden\|smoke\|regression\|holdout\|adversarial [--agent helpdesk]` · `agentsdoc eval-noise` · `agentsdoc eval-routing` · `agentsdoc cases sync\|list\|confirm\|retire` · `agentsdoc judge label\|agreement` |
| catch / learn | `agentsdoc detect` · `agentsdoc incidents` · `agentsdoc learn <incident>` · `agentsdoc confirm <case>...` |
| fix / prove | `agentsdoc investigate <incident>` · `agentsdoc gate <proposal>` · `agentsdoc proposals` · `agentsdoc loop [--once]` (all of the above, on an interval) |
| human | `agentsdoc approve <proposal> --reason ...` · `agentsdoc reject <proposal> --reason ...` |
| release | `agentsdoc release status\|tick\|shadow\|rollback\|start\|policy` |
| paper trail | `agentsdoc chain <incident>` · `agentsdoc trace-fix <proposal>` · `agentsdoc audit` |
| safety | `agentsdoc guard scan\|budget\|safeguards\|safeguard\|verify\|holdout-refresh\|holdout-trend` · `agentsdoc redteam run\|fp` · `agentsdoc db-roles` |
| chaos | `agentsdoc chaos start <fault> --target fixit:run_tests` · `agentsdoc chaos stop\|list\|schedule\|report` |
| durable runs | `agentsdoc durable list\|steps\|resume\|bench` |
| routing | `agentsdoc router train\|apply\|show\|explain` |

</details>

## 📚 Read more

* [Design doc](docs/design.md): goals, the loop, the gate rule, alternatives rejected, risks, limitations
  ([ADRs](docs/adr/))
* [Failure report (rehearsal)](docs/failure-report.md): a bad fix that got through, and what changed
* [Load test](docs/results/loadtest.md) · [Red-team](docs/results/redteam.md) ·
  [Routing v1](docs/results/routing-v1.md) / [v2](docs/results/routing-v2.md) ·
  [Crash-resume](docs/results/crash-resume.md) · [Rollback](docs/results/phase4-rollback.md)
* [Mac setup with real models](docs/mac-setup.md) · [Add Agent's Doc to your agent](docs/integrations.md) ·
  [Contributing](CONTRIBUTING.md)

## 🎯 Scope

On purpose, Agent's Doc is a **single-node, self-hostable** tool. It is not, and will not grow into, a
multi-tenant SaaS, a Kubernetes platform, a billing system, or a model-training tool (the learned router is a
tiny logistic regression over eval results).

**Privacy:** everything runs on your machine. Agent's Doc collects nothing and sends your prompts and data
nowhere; hosted model APIs are used only if you add their keys yourself, and every model chain ends in a local
model.

**Adopters:** 0 outside users so far. Try it and add yourself to [ADOPTERS.md](ADOPTERS.md).

## 📄 License

[MIT](LICENSE) © Agent's Doc contributors
