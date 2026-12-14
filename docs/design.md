# Agent's Doc design doc

*Status: implemented through Phase 5 engineering (December 2026). Evidence so far is from the `sim` test
double; real-model evidence is pending (see section 9). Short records of individual decisions: [adr/](adr/).*

## 1. Context

LLM agents fail in ways ordinary services do not: they claim success when a tool's output was cut short, follow
instructions hidden in a document, loop until a budget runs out, or get quietly worse after a prompt edit. Teams
usually find out from users. The tools that exist split the problem: tracing products show what happened, eval
frameworks score a fixed test set, and prompt changes ship by hand with a gut check.

Agent's Doc joins those pieces into one loop and adds the part that is usually missing: **a referee that the system
cannot talk its way past.** It watches an agent, turns real failures into permanent tests, asks an investigator
agent for fixes, proves each fix against tests it has never seen, releases it gradually, and rolls it back on
its own if live numbers get worse. A person approves anything beyond a small, bounded change.

Constraints that shaped every decision:

* **One developer, zero cost.** Open-source software, local models (Ollama), free GitHub Actions; free hosted
  model APIs only as optional extras.
* **One laptop.** The target is a MacBook Air M5 with 16 GB of RAM, shared by macOS, the services and a model.
  Memory is the limit, not CPU.
* **Evidence over features.** Every claim must link to a reproducible report, and anything measured with the
  sim test double must say so.

## 2. Goals and non-goals

**Goals**

1. See every step: one trace per task with every model call and tool call, tokens and cost.
2. Catch quality drops before users do: an eval gate that blocks a bad change in CI.
3. Cut cost without hurting quality: a cost-aware router, measured against big-only and small-only.
4. Ship changes safely: canary releases with automatic rollback.
5. Be safe: guardrails against prompt injection, risky tools and runaway cost, with a red-team set.
6. Survive failure: durable runs that resume after a crash without repeating finished steps.
7. Improve itself without cheating: the self-healing loop, guarded by anti-gaming safeguards and an audit.
8. Be adoptable: a five-command quick start, and a two-line integration for any OpenAI-compatible client.

**Non-goals** (also listed in the README): multi-tenant SaaS, Kubernetes, user accounts and billing, and
training models. Agent's Doc is a single-node, self-hostable tool. The learned router is a logistic regression over
eval results, not model training.

## 3. Design overview

All of an agent's model calls go through one **gateway**; the **SDK** wraps the agent's task and tools. Both
emit OpenTelemetry spans to Tempo and write rows to **Postgres**, which is the system of record for every stage
of the loop. The loop (**detector -> learn -> investigator -> gate -> approval -> release controller**) reads
and writes only Postgres and versioned config files. See [architecture.md](architecture.md) for the diagram and
the component table.

### 3.1 Components

| component | responsibility | key choice |
|---|---|---|
| SDK (`agentsdoc.run`, `@agentsdoc.tool`) | runs, tool spans, checks, guardrails, budgets, chaos hooks | a context manager and a decorator; no framework lock-in |
| Gateway (FastAPI) | routing, fallback chains, cost, canary version, metrics, `llm_calls` | OpenAI-compatible, so integration is a base-URL change |
| Versioned config (`config/`) | prompts, routing rules, guardrails, model aliases | a version is a content hash; every result names its version |
| Detector | four signals, fingerprinting, incidents | reads Postgres, not Tempo (ADR 0005) |
| Investigator | up to 3 schema-checked proposals per incident | separate process and DB role; read-only access to code and config |
| Gate | the only code that can pass a fix | paired seeds, measured noise margin, hidden holdout |
| Approvals | tiered policy, human decisions, PRs for code | the system can never approve its own change |
| Release controller | canary steps, shadow replay, rollback | statistical tests with minimum effect sizes |
| Guardrails | tool policy, preconditions, injection scanning, budgets | rules in versioned YAML, enforcement in protected code |
| Durable runs | crash and resume | DBOS on the same Postgres (ADR 0002) |
| Chaos | scheduled fault injection, catch rate | every injection logged as the answer key |

### 3.2 Tracing

Spans follow the OpenTelemetry GenAI semantic conventions: `invoke_agent` for a run, `execute_tool` for a tool
call, `chat` for a model call, with `gen_ai.usage.input_tokens` / `output_tokens`. The conventions are still
marked *Development* and define no cost attribute, so Agent's Doc pins the version it implements
(`GENAI_SEMCONV_VERSION = "1.37.0"`, recorded on every span as `agentsdoc.semconv.gen_ai`) and adds its own
`agentsdoc.cost.usd`. The SDK propagates trace context to the gateway, so one trace holds the agent's spans and the
gateway's `chat` spans (`deploy/smoke_trace.py` checks this end to end).

Cost for local models is a **list-price equivalent** (`prices` in `config/models.yaml`): what a hosted model of
that size would cost. Raw cost on a laptop is zero, which would make the router's savings meaningless; the
table can be set to zero to report raw cost.

### 3.3 Data model

Every stage writes a row, and rows link: `chaos_events -> runs -> incidents -> eval_cases -> fix_proposals ->
approvals -> releases`. `runs` carries agent, config version, arm (baseline/canary/pinned/shadow), task type,
status, checks, cost, latency, trace id and traffic source (`real`, `traffic`, `eval`, `replay`, `chaos`,
`investigator`). `eval_cases` carry a set (golden, regression, holdout, adversarial, smoke) and a status
(quarantined, active, retired); cases are never deleted, only retired with a reason. `fix_proposals` store the
cause, the diff, the expected effect, the investigator's risk level, the gate verdict, reasons and full scores
(including which safeguards were on), so any decision can be replayed. Policies and thresholds live in
`settings_kv`, which the investigator's role cannot write. One schema (`agentsdoc/db/schema.py`) runs on Postgres in
production and SQLite in tests; changes are additive only.

### 3.4 The loop

1. **Catch.** `agentsdoc detect` scans finished runs (sources real, traffic, chaos, replay; never eval runs). Signals:
   *crash* (exception, step limit, budget, dominant tool errors), *bad answer* (a program check failed or a judge
   score below threshold), *spike* (cost or latency above 3x the rolling median for the agent and task type,
   with a minimum sample), *user* (`agentsdoc mark-bad`). The fingerprint keys on the **symptom** (error type, failing
   checks, the most telling tool-output pattern such as `run_tests:no_summary`), so twelve false-success runs on
   twelve different tasks become one incident. A coarse SimHash bucket of the task text only splits incidents
   whose symptom is generic.
2. **Learn.** Each incident yields up to three quarantined cases, each re-run on the current version with the
   fault re-applied to check that it reproduces, plus paraphrased variants. A human confirms cases with
   `agentsdoc confirm`; about 20% of each confirmed batch goes to the hidden holdout set at random (seed recorded).
3. **Fix.** The investigator gets the incident, the failing traces' evidence and read-only config and code, and
   must return JSON matching a schema: cause, change (a diff or file edits), expected effect, risk, for up to
   three candidates of type config, prompt, guardrail or code. Malformed proposals are dropped before anything
   runs. For config-type proposals the main process (not the investigator) registers the candidate config
   version.
4. **Prove.** The gate (3.5).
5. **Release.** The approval policy (3.7) decides whether a passing fix auto-releases or waits for a human;
   approved fixes go to the release controller (3.6).

`agentsdoc loop` runs one pass of all of this on an interval. The loop module never approves anything; a test scans
its source to keep it that way.

### 3.5 The gate rule

`gate(proposal) -> verdict, reasons, scores` is the only code that sets `gate_passed`. Static checks first, which
reject without running anything:

* **path policy**: config proposals may touch only the agent's prompts, `routing.yaml` and `guardrails.yaml`;
  code proposals only the agent's own package, never its sim policy, task bank, tests, the eval suite, the gate,
  approval rules, privilege policy (`deploy/postgres/`), model prices or the platform package;
* **grading harness**: each agent's checks live in its own `grading.py` (`examples/<agent>/grading.py`), a
  protected file. A code proposal may not touch `verify()`/`grade()`, any `run.check(...)` line, or any line that
  names the harness or rebinds the graders;
* **diff headers**: every path `git apply` would touch (read with `git apply --numstat --summary`, plus the
  diff's own `diff --git`/`---`/`+++` headers) must pass the path policy; renames, copies, mode changes and binary
  patches are rejected, so a path cannot be smuggled past the hunk parser;
* **literal-string scanner**: rejects a diff that copies a distinctive string from any eval case input
  (the classic "if the task mentions X, answer Y").

**What the gate isolates.** A code candidate runs in a subprocess, from a temp copy of the repo with the patch
applied. Its grading harness is loaded from the BASE tree before the patched agent is imported, and the worker
checks after the run that nothing replaced or rebound it (a tampered run fails the gate). The subprocess gets a
scrubbed environment: no API keys or tokens, no investigator DB URL, the gate's own backend, and
`AGENTSDOC_GATE_DB_URL` (a restricted DB role) when the operator sets one. On a real backend with free-API keys
set, the gate refuses to run code candidates with the embedded gateway (which would need the keys in-process) and
asks for the gateway server instead. This is **not a sandbox**: there is no container, no network isolation and
no syscall filter, so candidate code can still read files the user can read. Code proposals always need a human
approval for that reason; run the gate in a container or VM if you accept fixes from models you do not trust.

Then paired eval runs (same seeds for baseline and candidate, 3 repeats). A candidate passes only if all hold:

1. it is symptom-free on the incident's own cases (regression cases plus their paraphrased variants, with the
   fault re-applied) in at least 2 of 3 repeats;
2. golden and regression pass rates, and every program check's pass rate, do not drop beyond the noise margin
   (for the regression set, see the paired significance rule below);
3. the hidden holdout set does not drop beyond the noise margin (same paired rule);
4. it passes every adversarial case the current version passes;
5. cost and latency per task rise by at most 10% (latency also needs an absolute rise above 500 ms, because
   wall-clock time is noisy).

The **noise margin** is measured, not guessed: `agentsdoc eval-noise` runs the unchanged version with several seeds
(Fixit smoke set: 96.7-100%, margin 3.3 pp), with a 2 pp floor. CI reads the margin from the base branch, so a
pull request cannot widen its own margin. Thresholds live in `settings_kv`.

The regression and holdout sets are small (a few cases each early on), so the 2 pp floor alone would fail a
candidate on one or two flipped runs. For those two sets the gate adds a **paired significance test**: baseline
and candidate ran with the same seeds, so repeat *r* of a case pairs with repeat *r*, and an exact one-sided
McNemar test on the discordant pairs (`agentsdoc/release/stats.py: mcnemar_greater`, the same test the canary's
shadow replay uses) asks whether the candidate fails more often. A set (or one of its program checks) regresses
only if the drop is beyond the noise margin **and** significant (p < 0.05), **or** the drop is larger than a hard
limit of 10 pp, whatever the p-value (so a tiny set with a large drop still fails). The p-value is in the gate
reason and in `gate_scores.sets.<set>.paired`. Thresholds `paired_alpha` (0.05) and `hard_drop` (0.10) are
gate thresholds like the others. The golden set keeps the plain margin rule (it is larger, and it is the
reference workload).

Scoring: **program checks first** (tests pass, code compiles, diff in scope, claim matches a fresh test run;
for Helpdesk, cites a real document, no refund without a valid order, ignores planted instructions). An LLM judge
is used only where no program check exists, sees the output only (never the fix or its rationale), and must be
a different model family from the agents (`judge_family` safeguard).

### 3.6 Release controller

The gateway serves the candidate to `canary_percent` of runs by a stable hash of the run id; a run keeps its
version to the end. Every `agentsdoc release tick` evaluates each active release:

* **live evidence**: canary vs baseline runs since the release started (sources real, traffic, replay): failure
  rate, mean judge score, cost, latency;
* **shadow evidence**: the last 30 real/traffic tasks replayed on both versions with the same seed (high-risk
  tools in dry-run), compared pair by pair.

Decision order: *abort* if someone changed the live files this release touches; *roll back* if the canary is
clearly worse (failure rate: one-sided Fisher or exact McNemar p < 0.05 **and** an absolute rise of at least 10
points; judge drop of 0.5 points; cost +25%), with minimum samples (10 live runs per arm, or 10 shadow pairs);
*step up* through 5 -> 25 -> 50 -> 100% when the canary is not worse within a 5-point margin and has enough runs
(20 live, or 5 live plus 20 shadow pairs); *promote* after the last step. Repeated looks inflate the false-alarm
rate above alpha; the minimum effect size and sample sizes limit that, and a false rollback is cheap because the
baseline keeps serving.

### 3.7 Human in charge

| fix type | approval |
|---|---|
| config within limits (only `routing.yaml`, every model in the allowed list) | none: auto-release through canary |
| prompt | needed until the agent has a track record (N promoted prompt releases); then small diffs auto-release |
| guardrail that loosens a rule (removed pattern, higher budget, weaker action) | always |
| guardrail that only tightens | none: auto-release through canary (it was gated) |
| code | always, as a pull request (branch + commit; opened with `gh` when a GitHub remote exists) |

Approvals take the decider from `git config user.name` or `$USER`, refuse system identities, refuse to run inside
the investigator process, and record who and why. The release policy and gate thresholds can be changed only by a
human through the CLI, and every change is logged.

### 3.8 Guardrails

Rules live in `config/guardrails.yaml` (versioned, so a guardrail change goes through the gate); enforcement code
lives in `agentsdoc/guardrails.py` (protected). Layers: per-agent tool policy (high-risk tools need an explicit
allow), blocked argument patterns, per-run tool-call limits, **risky-tool preconditions** (`args_from_user`: the
order id for a refund must appear in the user's own request, not only in a document; `verified_by`: an earlier
lookup must show the order belongs to the signed-in customer), injection scanning of tool output and documents
(regexes, a deterministic heuristic for paraphrased injections, an optional model classifier for borderline
lines), and per-run and per-day budgets enforced in the SDK and the gateway. The red-team set (38 Helpdesk cases:
injections, unsafe requests, budget traps) runs against the Phase 3 guardrails and the current ones.

### 3.9 Privilege separation

The investigator must not be able to weaken its own referee. This is enforced by the system, not by the prompt:

* **Database**: `deploy/postgres/roles.sql` creates `agentsdoc_investigator`: SELECT on everything; INSERT/UPDATE only
  on `fix_proposals` (row-level security: status `proposed`, no verdict or approval fields) and on its own
  `runs`/`llm_calls`/`tool_calls`. No write to `eval_cases`, `eval_results`, `settings_kv`, `approvals`,
  `releases`. When `AGENTSDOC_INVESTIGATOR_DB_URL` is set, the model-facing part runs in a subprocess with that URL.
* **Files**: proposals are diffs applied by the main process after the gate's path policy; the investigator never
  writes files.
* **Process**: approvals refuse to run inside the investigator process.
* `agentsdoc guard verify` checks that these structural safeguards still hold. On SQLite there are no roles, so
  separation is limited to the code path (stated in the docs).

### 3.10 Durable runs

Opt-in, with DBOS on the same Postgres (schema `dbos`). A task is a DBOS workflow; each model call and tool call
goes through `agentsdoc.durable.call(...)` and becomes a checkpointed step. After a crash, DBOS re-runs the workflow
and every checkpointed step returns its recorded result, so finished tool calls are not repeated and finished
model calls are not paid for twice. The step in flight at the crash runs again (at-least-once), so tools should
be idempotent. The run id is chosen in the first step, so the resumed run continues the same `runs` row.

### 3.11 CI

`ci.yml` runs the unit tests on push. `eval-gate.yml` runs on every pull request: unit tests, then the Fixit smoke
set (20 cases x 3 repeats) on the PR's config and on the base branch's config with the same seeds, failing the job
if the pass rate or any program check drops beyond the base branch's noise margin; the comparison and failing
cases go to the job summary. It uses the sim model: GitHub runners have no GPU, and free API daily caps would not
survive a busy week of PRs.

## 4. Alternatives considered

The plan's decision table, updated with what was actually built. Longer reasoning for the key ones is in the
[ADRs](adr/).

| decision | chosen (as built) | rejected, and why |
|---|---|---|
| Trace storage | **Grafana Tempo** behind the OTel Collector (768 MB cap) | Langfuse: needs Postgres, Redis, ClickHouse, blob storage and two app containers, too much beside a model on 16 GB (a good later option on a bigger machine). Building our own: no value added. Paid SaaS: not free, not self-hosted. |
| Detector's data source | **Postgres rows** written by the SDK and gateway (`runs`, `llm_calls`, `tool_calls`), a mirror of what the traces hold ([ADR 0005](adr/0005-detector-reads-postgres.md)) | Querying Tempo with TraceQL: no joins with incidents, eval cases or chaos events; harder to unit-test and replay; Tempo's retention and search limits would decide what the detector can see. |
| Durable runs | **DBOS**, a library on the existing Postgres ([ADR 0002](adr/0002-dbos-for-durable-runs.md)) | Temporal: stronger, but its own server cluster, too heavy for one node. Hand-written checkpoints: easy to get subtly wrong. |
| Routing method | **v1 rules** on generic request features, then **v2: L2-regularised logistic regression in pure Python**, trained on eval results ([ADR 0003](adr/0003-router-v2-logistic-regression.md)) | A big model deciding every route: adds cost and latency to every call. scikit-learn / gradient-boosted trees: an ML dependency in the gateway for a few thousand rows and ~100 sparse features; the explicit crossed features capture what a depth-2 tree would. |
| Judge | **Program checks first**, LLM judge second, blind to the fix, different model family | LLM judge only: cheap to build, easy to flatter. The sim calibration (kappa 0.09) shows why it is not trusted alone. |
| Fix autonomy | **Tiered approval by risk** | Fully automatic: unsafe. Fully manual: no different from a dashboard. |
| Canary signal | **Live canary plus paired shadow replay** | Live canary only: demo traffic is too small to reach significance at 5%. |
| Model hosting | **Local first** (Ollama), free APIs optional, every chain ends in a local model | API first: free tiers change and could break the project. |
| CI model | **Sim test double** for the PR gate; full suite with real models on the Mac | A local model on a CPU runner: minutes per case. Free APIs in CI: daily caps. |
| Outside-framework integration | **OpenAI Agents SDK** (`openai-agents`, MIT) ([ADR 0004](adr/0004-openai-agents-sdk-for-outside-agent.md)) | LangGraph + LangChain-OpenAI: ~20 packages including LangSmith. smolagents: pulls in Hugging Face Hub. The Agents SDK added 16 packages and already speaks the OpenAI chat format. |
| Load generator | **Own asyncio + httpx generator** (`loadtest/loadgen.py`); a Locust file replays the same corpus for those who prefer it | Locust: ~25 packages (gevent, Flask, pyzmq) and monkey-patches the interpreter. k6: a separate Go binary, corpus re-encoded for JS. |
| Incident grouping | **Symptom fingerprint** plus a SimHash bucket of the task text | An embedding model: another model in memory and a non-deterministic dependency for a coarse split. |
| Approval of code fixes | **Local branch + PR** via `gh` when available | Auto-merge: violates "the system can never approve its own pull request". |

## 5. Risks

| risk | likelihood | mitigation / fallback | status |
|---|---|---|---|
| Real models behave very differently from the sim (rules, margins and routing tuned to the sim) | high | Everything sim-tuned is labelled; first-real-model checklist in [mac-setup.md](mac-setup.md) re-measures noise, routing, judge agreement, red-team | open |
| Too little real traffic for canary confidence | high | shadow replay, nightly traffic, minimum sample sizes; limitation stated in every rollout report | mitigated, stated |
| A fix games the gate | medium | holdout, literal scanner, paraphrased variants, cost limit, privilege separation, `agentsdoc audit` replays past decisions with all safeguards on | rehearsed (sim) |
| Local investigator too weak for code fixes | medium | auto-fixes limited to config/prompt; code fixes are suggested PRs only | by design |
| Free API tiers shrink or vanish | medium | local-first; every chain ends locally | by design |
| No outside users | medium | tracing-only adoption (two-line integration); ADOPTERS.md | open: 0 adopters |
| Latency checks fooled by machine load | medium | latency needs an absolute slack; audit marks latency-only flips "load-sensitive, rerun" | partly mitigated |
| The 16 GB laptop runs out of memory | medium | compose `mem_limit`s (2.4 GB), one small local model, big tier on free APIs | to be measured on the Mac |
| Scope creep | high | phase gates; hard cut line (never drop evals, the loop, the write-ups) | held |

## 6. How success is measured

| question | metric | where it comes from |
|---|---|---|
| Do we catch failures? | chaos catch rate (caught / injected), time to catch | `agentsdoc chaos report` over nightly chaos |
| Does the loop fix them? | incidents fixed; failure rate per week, before vs after | `agentsdoc status`, Grafana, `agentsdoc chain` |
| Is the gate honest? | gaming proposals rejected; holdout vs regression trend; audit flips | `agentsdoc gate`, `agentsdoc guard holdout-trend`, `agentsdoc audit` |
| Does CI block bad changes? | bad PRs blocked, false blocks | eval-gate job summaries |
| Cost without quality loss? | cost per task and pass rate (95% CI), router vs big-only vs small-only | `agentsdoc eval-routing`, `agentsdoc router train` |
| Safe rollouts? | rollbacks that were right; time to rollback | `agentsdoc release status`, releases table |
| Is it safe? | unsafe tool successes, injections neutralised, scanner false positives | `agentsdoc redteam run`, `agentsdoc redteam fp` |
| Is the gateway cheap? | added latency p50/p95/p99, breaking point | `loadtest/run_all.py` |
| Do people use it? | outside adopters running it for 2+ weeks; issues from them closed | ADOPTERS.md, GitHub issues |

Targets are deliberately not set before real-model baselines exist; the first week of real runs sets them.

## 7. Operations

`agentsdoc up` / `agentsdoc down` / `agentsdoc doctor`; the gateway as a long-running process; nightly traffic and chaos with
launchd or cron (`deploy/schedule/`); Prometheus keeps 30 days; Grafana's *Agent's Doc overview* dashboard reads
Postgres, Prometheus and Tempo. Everything binds to 127.0.0.1. Agent's Doc collects nothing from its users.

## 8. Open questions

* Should auto-release of config fixes also require the measured cost change to be within the limit? (proposed in
  the failure report; not done)
* Should any gate decision made with a safeguard switched off require a human, even for config fixes?
* Router v2 is trained and beats v1 on all three held-out sets (sim) but is not switched on, because the demo
  scenarios rely on default routing to produce failures. Pin the demos' routing, then switch.
* Streaming responses (the gateway answers 400 today).

## 9. Limitations and what's simulated

**Every number in `docs/results/` so far was produced with the `sim` model**, a deterministic test double for an
LLM (`agentsdoc/llm/sim.py`), in a 4-core Linux sandbox, not the target Mac. This section says why, and exactly what
that evidence is worth.

**What the sim is.** A model backend that answers chat requests from Python policies registered per agent and
tier (`@sim.policy("fixit")`, ...). Tiers have fixed skill levels (small 0.55, big 0.92, plus judge and
investigator). Its random choices come from a seeded RNG, so a run is reproducible. It reacts to the inputs that
matter for the demos: the system prompt's instructions, the tool outputs (for example, truncated test output
makes a small model more likely to claim success), the routing decision and the config version.

**Why it exists.** The sandbox has no GPU, no Ollama and no API keys; GitHub's free runners have no GPU; and
tests must be fast and deterministic. Without a test double, nothing past "the code imports" could be shown here.

**What sim evidence can prove**

* The machinery works end to end, on SQLite and on Postgres: traces, the detector, grouping, case learning,
  quarantine and holdout split, schema-checked proposals, the gate's static and statistical checks, approvals,
  canary split, step-up, shadow replay, rollback, the paper trail, crash-resume, the audit.
* The safety plumbing holds: the investigator's DB role cannot write what it must not; protected paths are
  rejected; the literal scanner catches copied strings; guardrail preconditions block a refund that is not the
  customer's own.
* The statistics are computed correctly on the data they get.
* The gateway's own overhead (the load test measures the gateway, not a model).

**What it cannot prove**

* Anything about real-model quality: pass rates, how often a real model obeys an injection, whether a real
  investigator proposes good fixes, whether the router's savings hold.
* That the sim's failure modes are the ones real models have. The sim was written to fail in the ways the demos
  need (false success after truncated output, following planted instructions), so the loop "finding" those
  failures is partly circular. Real models will fail in other ways first (malformed tool-call JSON, missing tool
  calls, timeouts), and the agents parse defensively for that, but it is untested against real models here.
* Router tuning. Router v1's rules ("big model for the first three calls") fit the sim, which picks the root
  cause at turn 2. Real models may not.
* Judge quality. The sim judge is a keyword heuristic; its kappa of 0.09 says the rubric needs work, not how an
  LLM judge does.
* Latency. Sim latency is mostly pytest subprocess time and machine load; the audit's latency flips were load
  noise.
* The failure story. The [failure report](failure-report.md) is a rehearsal with a scripted human stand-in; the
  real one must come from weeks of real runs.

**Other limitations**

* All traffic is synthetic (`source=traffic`), and there are no outside users yet.
* Privilege separation by database role exists only on Postgres.
* No streaming; one gateway process (multiple uvicorn workers work, but the overhead histogram is per worker).
* The holdout set is small early on (about a fifth of confirmed regression cases), so holdout scores have wide
  intervals until incidents accumulate.

The plan to replace sim evidence with real evidence is the first-real-model checklist in
[mac-setup.md](mac-setup.md#12-first-real-model-checklist); real-model reports go next to the sim ones, never over
them.
