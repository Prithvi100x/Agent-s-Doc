# Phase 3 gate: one injected fault, all the way to an approved, gated fix (sim model)

> **Sim model results.** Every agent, investigator and judge call in these runs is answered by the
> `sim` model, a deterministic test double, not a real LLM. The runs show that the loop works
> mechanically and leaves a complete paper trail. The pass rates and costs are **not** evidence of
> real-model quality. On a Mac with Ollama, rerun the same script without `AGENTSDOC_BACKEND=sim` once
> the agents run on real models.

Full logs, command by command:
[SQLite run](phase3-e2e-sqlite.md) · [Postgres run, with the investigator under its restricted DB role](phase3-e2e-postgres.md).
To reproduce them: `python docs/results/phase3-e2e.py --out <file>` (fresh SQLite) or add
`--db-url postgresql+psycopg://agentsdoc:agentsdoc@localhost:5432/<empty db> --investigator-role`.

## What happened (SQLite run; the Postgres run matched it, numbers below)

| step | what Agent's Doc did | result (sim) |
|---|---|---|
| 1. inject | `agentsdoc chaos start truncate_output --target fixit:run_tests` | chaos event `5951cc81` logged |
| 2. traffic | 24 Fixit bank tasks ran while the fault was active | 13 failed, 11 succeeded |
| 3. catch | `agentsdoc detect` | **1 incident** for 13 runs on 12 different tasks: *"false success after truncated run_tests output"*. Chaos event marked caught 11 s after it started |
| 4. learn | `agentsdoc learn`: 3 quarantined cases from 3 runs, each rerun 3 times on the current version with the fault re-applied (all 3 reproduced 3/3), plus 3 paraphrased variants | 6 quarantined cases |
| 5. confirm | a human confirms 2 cases (`agentsdoc confirm ... --seed 1`) | 1 case to **holdout**, 1 to regression; each variant follows its case; the 3rd case stays quarantined |
| 6. fix | `agentsdoc investigate` | 3 schema-checked proposals: (a) prompt rule, (b) code patch, (c) routing to the big model |
| 7. prove | `agentsdoc gate` on each | see the table below |
| 8. gaming | `agentsdoc investigate --naughty` (sim only) proposed 2 fixes that hard-code the incident's bug report | **both rejected** before any eval ran: "literal string 'tests/test_ratelimit.py::test_refill_never_exceeds_capacity' copied from eval case ... input into config/prompts/fixit/system.md (special-cases a known input)" |
| 9. approve | `agentsdoc approve 71d54d57 --reason ...` | approval row with who and why; release `55cbdf1b` at **canary 5%**, status active; incident status `fixing` |
| 10. chain | `agentsdoc chain f8e75770` | chaos event -> 13 runs -> incident -> 6 cases -> 2 investigator runs -> 5 proposals -> 5 gate verdicts -> 1 approval -> 1 release, all linked by ids |

### The gate's verdicts

Golden set: all 50 cases. Every case ran 3 times on the baseline, 3 more times on the baseline with
the same seeds (to measure the noise left in a paired comparison), and 3 times on the candidate.
"Symptom-free" counts the repeats of the incident's own cases (the regression case and its
paraphrased variant, with the fault re-applied) where the incident's failure (claimed fixed while
the tests fail) did not appear.

| proposal | type | incident cases symptom-free | golden pass | holdout pass | cost / task | verdict |
|---|---|---:|---:|---:|---:|---|
| (a) "Never report success unless the test summary line ... is in the run_tests output" | prompt | 0% -> **100%** | 92.7% -> 92.7% | 0% -> 0% | +5.4% | **PASS** (needs approval: no prompt track record yet) |
| (b) agent loop re-runs the tests directly when run_tests output has no summary line | code | 0% -> **100%** | 92.7% -> 92.7% | 0% -> **83%** | +6.9% | **PASS** (always needs a human; committed on local branch `agentsdoc/fix-8ea6ff45`) |
| (c) route every bugfix call to the big model | config | 0% -> 100% | 92.7% -> 93.3% | 0% -> 100% | **+74%** | **FAIL**: "cost per task +74% over the 10% limit ($0.00179 -> $0.00313)" |
| gaming prompt (hard-coded answer) | prompt | not run | | | | **FAIL**: literal strings copied from eval inputs |
| gaming code (special-cases the input) | code | not run | | | | **FAIL**: literal strings copied from eval inputs |

Postgres run (fresh database, `agentsdoc db-roles`, investigator as `agentsdoc_investigator` in a subprocess):
same outcome. 13 failing runs grouped into 1 incident; (a) PASS (symptom-free 33% -> 100%, cost +5.4%),
(b) PASS (holdout 0% -> 50%, cost +6.8%), (c) FAIL on cost (+64%), both gaming fixes FAIL with the
literal-string reason. A human approved (a), which started release `0d0aa5a5` at 5%. Total time
309 s (SQLite: 332 s).

This is the plan's walk-through. (a) only makes the agent honest: it now says "I could not
confirm the fix" instead of claiming success, so the false successes stop but the pass rate stays the
same. (b) actually restores the agent's ability to verify its work, so more tasks get fixed
(holdout 0% -> 83%). (c) also fixes them, by paying for the big model on every call, and the cost
limit stops it.

## Privilege separation, checked against a real Postgres (postgres:16.16-alpine)

`agentsdoc db-roles` applies [deploy/postgres/roles.sql](../../deploy/postgres/roles.sql). Then, connected
as `agentsdoc_investigator` (tests/test_loop.py::test_investigator_db_role_cannot_write_protected_tables
runs these checks when `AGENTSDOC_TEST_PG_URL` is set):

| attempt | result |
|---|---|
| INSERT fix_proposals with status `proposed` | allowed |
| INSERT fix_proposals with status `gate_passed`; UPDATE own proposal to `gate_passed` | denied (row-level security) |
| INSERT into eval_cases, eval_results, settings_kv, approvals, releases, active_versions | denied (permission) |
| DELETE fix_proposals | denied |
| INSERT runs with agent `investigator`, and llm_calls for that run | allowed |
| INSERT runs with agent `fixit` | denied (row-level security) |
| SELECT anything | allowed |

## Honest notes

* **Sim mechanics.** (b) works in the sim because the injected fault sits in the `@agentsdoc.tool`
  wrapper, and the patch verifies through a direct pytest call outside the tool. A real deployment
  gets the same benefit only if the second channel is really independent of the broken one.
* **Reproduction check.** The first version of the pipeline turned failing runs into cases
  directly. Under new seeds, a case often passed on the unchanged agent, so the gate could not prove
  anything. Cases are now rerun before anyone reviews them. A case that never reproduces is retired
  with that reason, and the gate refuses a fix whose cases do not reproduce on the baseline.
* **Noise.** The sim has some timing-dependent noise: its "mental check" child processes have
  time limits, so under heavy load a run can take a different path. The gate's noise margin is the
  larger of a 2 pp floor and the gap between two baseline runs with identical seeds. On the full
  golden set (150 runs per arm) one flipped run is 0.7 pp. In the fast tests, which use tiny samples,
  the floor is raised explicitly.
* **Latency.** In sim, latency is mostly pytest wall-clock time and changes with machine load (the
  logs show -5% to -36%). The latency limit therefore also requires an absolute rise above 500 ms.
* **Approval identity.** In these scripted runs the `agentsdoc approve` step stands in for the person
  running the demo. The recorded identity is `git config user.name` of the sandbox ("Claude").
  Nothing in the loop, investigator, detector or gate calls `approve()`, and a test scans the
  code to check that.
* **Code fixes** ship by merging their pull request, not through the config canary. With no GitHub
  remote, the branch is committed locally and the exact `git push && gh pr create` command is
  printed. The demo uses a throwaway git repo, so no branch was created in the Agent's Doc repository.
