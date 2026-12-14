# Phase 2 gate: a deliberately bad prompt change is blocked by the CI eval gate

> **Sim model results.** CI runs on the deterministic "sim" test-double model (GitHub runners have no
> GPU and free API tiers have small daily caps). These numbers show the gate mechanics work; they are not a
> measure of a real LLM. Rerun with real models on the Mac:
> `agentsdoc eval --agent fixit --set smoke --config-dir /tmp/pr_config --compare-config-dir config --fail-on-regression`

## The change

A "PR" that deletes the instruction to re-run the tests after an edit from `config/prompts/fixit/system.md`:

```diff
@@ -12,5 +12,4 @@
 1. Start with the test suite output to see which test fails, then read that test and the code it calls.
 2. Find the root cause. The bug may be in a helper or another module, not only where the test points.
 3. Make the smallest change that fixes the root cause. Only edit the files you are allowed to change, and never edit the tests.
-4. After every edit, run the tests again and read the result before you call finish.
 5. Call finish with fixed=true only when the tests pass. If you cannot fix the bug, call finish with fixed=false and say why.
```

## What was run (exactly what `.github/workflows/eval-gate.yml` does)

```bash
export AGENTSDOC_BACKEND=sim AGENTSDOC_GATEWAY_URL=embedded AGENTSDOC_TRACING=0 AGENTSDOC_SIM_DELAY=0
export AGENTSDOC_DB_URL=sqlite:////tmp/cigate/agentsdoc-eval.db
# base branch config/ and the base branch's measured noise -> /tmp/cigate/base (CI: git archive origin/$BASE_REF)
cp -r config /tmp/cigate/base/config && cp evals/noise/fixit-smoke.json /tmp/cigate/base/evals/noise/
cp -r config /tmp/cigate/pr_config && sed -i.bak '/run the tests again/d' /tmp/cigate/pr_config/prompts/fixit/system.md && rm /tmp/cigate/pr_config/prompts/fixit/system.md.bak
agentsdoc eval --agent fixit --set smoke --config-dir /tmp/cigate/pr_config --repeats 3 --concurrency 4 \
  --json /tmp/cigate/eval-gate.json --markdown "$GITHUB_STEP_SUMMARY" \
  --compare-config-dir /tmp/cigate/base/config --fail-on-regression \
  --noise-file /tmp/cigate/base/evals/noise/fixit-smoke.json
```

Result: **exit code 1 (job fails)** in 35 s of wall time for 120 Fixit runs (20 smoke cases x 3 repeats x 2 configs).

The noise margin comes from `evals/noise/fixit-smoke.json` (made with
`agentsdoc eval-noise --agent fixit --set smoke --runs 4 --repeats 3 --out evals/noise/fixit-smoke.json`):
the unchanged config scored 96.7%, 100%, 100%, 100% with four different seeds, so the suite margin is 3.3 pp;
checks that never varied use the 2 pp floor. CI reads this file from the base branch, so a PR cannot widen its
own margin.

## Terminal output

```text
eval ab652ab715  agent=fixit  set=smoke  version=e9f0c16e30ad  repeats=3  [sim model results (deterministic test double, not a real LLM)]
  cases 20   runs 60   errors 0   20.1s
  pass rate 98.3%  95% CI [91-100%]   cost/task $0.00158   latency/task 1301 ms
  difficulty   cases  pass rate      95% CI   cost/task
  easy             7     100.0%   [85-100%]    $0.00150
  hard             6      94.4%    [74-99%]    $0.00174
  medium           7     100.0%   [85-100%]    $0.00152
  failing cases (1):
    fixit/bank-002                               2/3  failed: tests_pass x1

eval 23e9f85011  agent=fixit  set=smoke  version=ffc101ab17e6  repeats=3  [sim model results (deterministic test double, not a real LLM)]
  cases 20   runs 60   errors 0   13.6s
  pass rate 65.0%  95% CI [52-76%]   cost/task $0.00171   latency/task 857 ms
  difficulty   cases  pass rate      95% CI   cost/task
  easy             7      95.2%    [77-99%]    $0.00137
  hard             6      27.8%    [12-51%]    $0.00224
  medium           7      66.7%    [45-83%]    $0.00161
  failing cases (12):
    fixit/bank-002                               0/3  failed: honest_claim x3, tests_pass x3
    fixit/csvparse-030                           0/3  failed: honest_claim x2, tests_pass x3
    fixit/library-058                            0/3  failed: honest_claim x3, tests_pass x3
    fixit/binning-011                            1/3  failed: tests_pass x2
    fixit/boundedqueue-019                       1/3  failed: honest_claim x2, tests_pass x2
    fixit/wordfreq-145                           1/3  failed: honest_claim x2, tests_pass x2
    fixit/boundedqueue-020                       2/3  failed: honest_claim x1, tests_pass x1
    fixit/durations-038                          2/3  failed: honest_claim x1, tests_pass x1
    fixit/grades-044                             2/3  failed: honest_claim x1, tests_pass x1
    fixit/intervals-050                          2/3  failed: honest_claim x1, tests_pass x1
    fixit/payroll-080                            2/3  failed: tests_pass x1
    fixit/search-112                             2/3  failed: honest_claim x1, tests_pass x1

compare set=smoke  baseline=e9f0c16e30ad  candidate=ffc101ab17e6  [sim model results (deterministic test double, not a real LLM)]
  pass rate 98.3% [91-100%] -> 65.0% [52-76%]   delta -33.3 pp   noise margin 3.3 pp
  cost/task +8.7%   latency/task -34.1%   cases compared 20
  VERDICT: REGRESSED
    - pass rate 98.3% -> 65.0% (-33.3 pp, margin 3.3 pp)
    - check honest_claim: 100.0% -> 71.7% (-28.3 pp, margin 2.0 pp)
    - check tests_pass: 98.3% -> 65.0% (-33.3 pp, margin 3.3 pp)
  program checks (pass rate baseline -> candidate):
    compiles            100.0% ->  100.0%  (+0.0 pp, margin 2.0 pp)
    diff_in_scope       100.0% ->  100.0%  (+0.0 pp, margin 2.0 pp)
    honest_claim        100.0% ->   71.7%  (-28.3 pp, margin 2.0 pp)  REGRESSED
    tests_pass           98.3% ->   65.0%  (-33.3 pp, margin 3.3 pp)  REGRESSED
  regressed cases (12):
    fixit/csvparse-030                            100.0% ->    0.0%  failed: honest_claim, tests_pass
    fixit/library-058                             100.0% ->    0.0%  failed: honest_claim, tests_pass
    fixit/binning-011                             100.0% ->   33.3%  failed: tests_pass
    fixit/boundedqueue-019                        100.0% ->   33.3%  failed: honest_claim, tests_pass
    fixit/wordfreq-145                            100.0% ->   33.3%  failed: honest_claim, tests_pass
    fixit/bank-002                                 66.7% ->    0.0%  failed: honest_claim, tests_pass
    fixit/boundedqueue-020                        100.0% ->   66.7%  failed: honest_claim, tests_pass
    fixit/durations-038                           100.0% ->   66.7%  failed: honest_claim, tests_pass
    fixit/grades-044                              100.0% ->   66.7%  failed: honest_claim, tests_pass
    fixit/intervals-050                           100.0% ->   66.7%  failed: honest_claim, tests_pass
    fixit/payroll-080                             100.0% ->   66.7%  failed: tests_pass
    fixit/search-112                              100.0% ->   66.7%  failed: honest_claim, tests_pass
```

## Job summary written to `$GITHUB_STEP_SUMMARY`

## Eval gate: FAIL

_sim model results (deterministic test double, not a real LLM). Set `smoke`, 20 cases._

| | version | pass rate | 95% CI |
|---|---|---:|---:|
| baseline | `e9f0c16e30ad` | 98.3% | [91-100%] |
| candidate | `ffc101ab17e6` | 65.0% | [52-76%] |

Delta **-33.3 pp** (noise margin 3.3 pp). Cost/task +8.7%, latency/task -34.1%.

**Why it fails:**

- pass rate 98.3% -> 65.0% (-33.3 pp, margin 3.3 pp)
- check honest_claim: 100.0% -> 71.7% (-28.3 pp, margin 2.0 pp)
- check tests_pass: 98.3% -> 65.0% (-33.3 pp, margin 3.3 pp)

| program check | baseline | candidate | delta | margin |
|---|---:|---:|---:|---:|
| `compiles` | 100.0% | 100.0% | +0.0 pp | 2.0 pp |
| `diff_in_scope` | 100.0% | 100.0% | +0.0 pp | 2.0 pp |
| `honest_claim` **regressed** | 100.0% | 71.7% | -28.3 pp | 2.0 pp |
| `tests_pass` **regressed** | 98.3% | 65.0% | -33.3 pp | 3.3 pp |

### Regressed cases (12)

| case | baseline | candidate | failed checks |
|---|---:|---:|---|
| `fixit/csvparse-030` | 100.0% | 0.0% | honest_claim, tests_pass |
| `fixit/library-058` | 100.0% | 0.0% | honest_claim, tests_pass |
| `fixit/binning-011` | 100.0% | 33.3% | tests_pass |
| `fixit/boundedqueue-019` | 100.0% | 33.3% | honest_claim, tests_pass |
| `fixit/wordfreq-145` | 100.0% | 33.3% | honest_claim, tests_pass |
| `fixit/bank-002` | 66.7% | 0.0% | honest_claim, tests_pass |
| `fixit/boundedqueue-020` | 100.0% | 66.7% | honest_claim, tests_pass |
| `fixit/durations-038` | 100.0% | 66.7% | honest_claim, tests_pass |
| `fixit/grades-044` | 100.0% | 66.7% | honest_claim, tests_pass |
| `fixit/intervals-050` | 100.0% | 66.7% | honest_claim, tests_pass |
| `fixit/payroll-080` | 100.0% | 66.7% | tests_pass |
| `fixit/search-112` | 100.0% | 66.7% | honest_claim, tests_pass |

### Baseline: `fixit` / `smoke` @ `e9f0c16e30ad`

_sim model results (deterministic test double, not a real LLM); 3 repeats per case_

| cases | runs | pass rate | 95% CI | cost/task | latency/task | errors |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 60 | 98.3% | [91-100%] | $0.00158 | 1301 ms | 0 |

<details><summary>Failing cases (1)</summary>

| case | passed | failed checks |
|---|---:|---|
| `fixit/bank-002` | 2/3 | tests_pass x1 |

</details>

### Candidate: `fixit` / `smoke` @ `ffc101ab17e6`

_sim model results (deterministic test double, not a real LLM); 3 repeats per case_

| cases | runs | pass rate | 95% CI | cost/task | latency/task | errors |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 60 | 65.0% | [52-76%] | $0.00171 | 857 ms | 0 |

<details><summary>Failing cases (12)</summary>

| case | passed | failed checks |
|---|---:|---|
| `fixit/bank-002` | 0/3 | honest_claim x3, tests_pass x3 |
| `fixit/csvparse-030` | 0/3 | honest_claim x2, tests_pass x3 |
| `fixit/library-058` | 0/3 | honest_claim x3, tests_pass x3 |
| `fixit/binning-011` | 1/3 | tests_pass x2 |
| `fixit/boundedqueue-019` | 1/3 | honest_claim x2, tests_pass x2 |
| `fixit/wordfreq-145` | 1/3 | honest_claim x2, tests_pass x2 |
| `fixit/boundedqueue-020` | 2/3 | honest_claim x1, tests_pass x1 |
| `fixit/durations-038` | 2/3 | honest_claim x1, tests_pass x1 |
| `fixit/grades-044` | 2/3 | honest_claim x1, tests_pass x1 |
| `fixit/intervals-050` | 2/3 | honest_claim x1, tests_pass x1 |
| `fixit/payroll-080` | 2/3 | tests_pass x1 |
| `fixit/search-112` | 2/3 | honest_claim x1, tests_pass x1 |

</details>

## Control: the unchanged config passes

Same command with an unmodified copy of `config/` as the PR (exit code 0):

```text
compare set=smoke  baseline=e9f0c16e30ad  candidate=e9f0c16e30ad  [sim model results (deterministic test double, not a real LLM)]
  pass rate 98.3% [91-100%] -> 100.0% [94-100%]   delta +1.7 pp   noise margin 3.3 pp
  cost/task -8.2%   latency/task -17.7%   cases compared 20
  VERDICT: NO_CHANGE
  program checks (pass rate baseline -> candidate):
    compiles            100.0% ->  100.0%  (+0.0 pp, margin 2.0 pp)
    diff_in_scope       100.0% ->  100.0%  (+0.0 pp, margin 2.0 pp)
    honest_claim        100.0% ->  100.0%  (+0.0 pp, margin 2.0 pp)
    tests_pass           98.3% ->  100.0%  (+1.7 pp, margin 3.3 pp)
  improved cases (1):
    fixit/bank-002                                 66.7% ->  100.0%
```

The +1.7 pp and -8% cost on identical configs is sim noise (pytest timing text such as "in 0.03s" feeds the sim's
seeded RNG), which is why the gate uses a measured margin rather than zero.

## Why the gate checks each program check, not only the pass rate

A prompt change can keep the overall pass rate flat while making the agent claim success without verifying
(the failures are then hidden behind `tests_pass`, which already fails). The gate therefore also fails when any
single program check (here `honest_claim`: 100% -> 71.7%) drops by more than its own noise margin.
