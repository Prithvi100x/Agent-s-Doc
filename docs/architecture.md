# Architecture

Agent's Doc is one Python package (`agentsdoc/`), one Postgres database, one CLI and a Docker Compose stack of
off-the-shelf services. All of an agent's model calls go through one gateway, every step is traced, and only
the eval gate decides whether a fix may ship. The reasoning behind each choice is in [design.md](design.md)
and the [ADRs](adr/).

```mermaid
flowchart LR
    subgraph agent["Your agent process"]
        A["agent loop<br/>agentsdoc.run(...)"] --> T["@agentsdoc.tool<br/>guardrails, budgets, chaos"]
        A -->|"OpenAI client<br/>base_url = gateway"| GW
    end

    subgraph host["Host (Mac: native)"]
        GW["Agent's Doc gateway<br/>FastAPI :8787<br/>router v1/v2, cost,<br/>canary split, guardrails"]
        OL["Ollama<br/>qwen3:4b / qwen3:8b / gemma3:4b"]
        API["free APIs (optional)<br/>Groq, Cerebras, Gemini"]
        SIM["sim test double<br/>(CI, tests)"]
        GW --> OL
        GW -.-> API
        GW -.-> SIM
    end

    subgraph docker["Docker Compose (~2.4 GB cap)"]
        PG[("Postgres<br/>runs, llm_calls, tool_calls,<br/>incidents, eval_*, fix_proposals,<br/>approvals, releases, chaos_events")]
        OC["OTel Collector"] --> TE["Tempo<br/>(traces)"]
        PR["Prometheus"]
        GF["Grafana"]
        GF --> PG
        GF --> TE
        GF --> PR
    end

    A -- "invoke_agent / execute_tool spans" --> OC
    GW -- "chat spans" --> OC
    A -- "runs, tool_calls rows" --> PG
    GW -- "llm_calls rows" --> PG
    PR -- "scrape /metrics" --> GW

    subgraph loop["Self-healing loop (agentsdoc loop)"]
        D["detector"] --> L["learn<br/>(quarantined cases)"]
        L --> H1{{"human:<br/>agentsdoc confirm"}}
        H1 --> I["investigator<br/>(restricted DB role)"]
        I --> G["gate<br/>(only code that passes a fix)"]
        G --> H2{{"approval policy /<br/>human: agentsdoc approve"}}
        H2 --> RC["release controller<br/>5 → 25 → 50 → 100%<br/>shadow replay, auto-rollback"]
    end

    PG --> D
    RC -->|"releases table"| GW
```

## Components

| component | code | what it does |
|---|---|---|
| SDK | `agentsdoc/sdk/core.py` | `agentsdoc.run(...)` opens a run (one `invoke_agent` span, one `runs` row), `run.client()` gives an OpenAI client pointed at the gateway with run headers, `@agentsdoc.tool` wraps tools (span, `tool_calls` row, guardrails, budgets, chaos faults), `run.check(...)` records program checks. |
| Gateway | `agentsdoc/gateway/app.py`, `router.py`, `router_v2.py` | OpenAI-compatible `/v1/chat/completions`. Resolves `model="auto"` with the router, walks the alias's fallback chain (`config/models.yaml`), computes list-price cost, writes `llm_calls`, exports a GenAI `chat` span and Prometheus metrics, applies model-level chaos faults and the daily budget. |
| Versioned config | `agentsdoc/versioning.py`, `config/` | Prompts, routing rules, guardrails and model aliases are files; a version is a hash of them. Canaries, evals and replays pin a version. |
| Telemetry | `agentsdoc/telemetry.py`, `deploy/otel-collector.yaml`, `deploy/tempo.yaml` | OpenTelemetry GenAI semantic conventions (pinned to 1.37.0) plus `agentsdoc.cost.usd`. OTLP/HTTP to the Collector, which forwards to Tempo. |
| Detector | `agentsdoc/detector/` | Reads finished runs from Postgres, applies the four signals (crash, bad answer, spike, user), fingerprints the symptom and groups runs into incidents; marks chaos events caught. |
| Learn | `agentsdoc/detector/learn.py`, `agentsdoc/evals/` | Incident -> quarantined eval cases (reproduction-checked) plus paraphrased variants; `agentsdoc confirm` moves them into the suite with a random ~20% holdout split. |
| Investigator | `agentsdoc/investigator/` | Reads the incident, failing traces and (read-only) config and code; returns up to 3 JSON proposals checked against a schema. Runs in a subprocess under the `agentsdoc_investigator` Postgres role when configured. |
| Gate | `agentsdoc/evals/gate.py`, `runner.py`, `safeguards.py` | Static checks (protected paths, literal-string scanner), then paired eval runs: incident cases, golden, regression, holdout, adversarial, cost and latency. The only code that sets `gate_passed`. |
| Approvals | `agentsdoc/approvals.py` | Tiered policy by fix type; human approvals and rejections with who and why; code fixes become a branch and pull request. |
| Release controller | `agentsdoc/release/` | Canary split by a stable hash of the run id, step-up schedule, shadow replay, statistical rollback, promotion. |
| Guardrails | `agentsdoc/guardrails.py`, `config/guardrails.yaml` | Tool policy, blocked argument patterns, risky-tool preconditions, injection scanning of tool output and documents, per-run and per-day budgets. |
| Durable runs | `agentsdoc/durable.py` | Optional DBOS workflows: each model and tool call is a checkpointed step, so a crashed task resumes from the last finished step. |
| Chaos | `agentsdoc/chaos/` | Tool and model faults on a schedule, logged in `chaos_events` (the answer key for the catch rate). |
| Demo agents | `examples/fixit`, `examples/helpdesk`, `examples/oss_agent` | Fixit (coding, 150 tasks), Helpdesk (support with a refund tool, docs with planted injections), Ledger (OpenAI Agents SDK). |
| Traffic | `agentsdoc/traffic.py`, `deploy/schedule/` | Nightly seeded mix of tasks, tagged `source=traffic`. |
| CI | `.github/workflows/` | Unit tests on push; on every pull request, the eval gate compares the PR's config with the base branch's on the Fixit smoke set (sim model). |

## Data model (Postgres; SQLite for tests)

All tables are defined in `agentsdoc/db/schema.py`. The chain that makes every fix traceable:

```
chaos_events ─(tool_calls.chaos_event_id, or a model-fault time window)─> runs
runs ─(incident_runs)─> incidents ─> eval_cases ─> fix_proposals ─┬─> approvals (who, decision, why)
 ├─ llm_calls (one per model call)                    gate verdict,  └─> releases (step history, outcome)
 └─ tool_calls (one per tool call)                    reasons, scores        └─> active_versions
```

Other tables: `eval_results` (one case x version x repeat), `config_versions`, `judge_labels`, `settings_kv`
(gate thresholds, approval policy, release policy, safeguard switches: tables the investigator's role cannot
write), `durable_runs`, `route_features` (router training data). `agentsdoc chain <incident>` prints the whole chain.

## One request, end to end

1. The agent opens `with agentsdoc.run(agent="fixit", task_type="bugfix", ...) as run:`. The SDK asks the release
   module which config version this run gets (baseline, or the canary candidate for a hash bucket of the run
   id), writes the `runs` row and starts the `invoke_agent` span.
2. Each model call goes to the gateway with `X-Agentsdoc-Run-Id`, `X-Agentsdoc-Agent`, `X-Agentsdoc-Task-Type` and
   `X-Agentsdoc-Version` headers. The gateway routes (`auto` -> `small` or `big`), calls the first reachable model
   in the chain, records the call and cost, and returns an OpenAI-shaped response.
3. Each tool call runs through `@agentsdoc.tool`: policy and precondition checks, budget checks, chaos faults,
   injection scanning of the output, then the `execute_tool` span and `tool_calls` row.
4. At the end the agent's program checks (`run.check`) decide success or failure; the run's cost is summed
   from `llm_calls`. The detector picks it up on its next scan.
