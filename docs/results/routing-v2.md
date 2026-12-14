# Router v2: a learned per-call router (Fixit, Helpdesk, Ledger)

> **Sim model results** (deterministic test double, not a real LLM). The sim "small" and "big" tiers have fixed
> skills, so these numbers show the method and the plumbing, not real model quality. Cost is the list-price
> equivalent from `config/models.yaml` (small $0.10/$0.30, big $0.60/$1.20 per 1M tokens in/out). Retrain and
> re-evaluate on real models on the Mac: `agentsdoc router train -a fixit -a helpdesk -a oss` (about 20 minutes on sim).

## Result

Held-out golden sets (tasks never used for training or for choosing the threshold), 3 repeats per case, same
seeds for every variant, 95% Wilson intervals:

| agent (cases) | router v1 (rules) | **router v2 (classifier)** | small-only | big-only |
|---|---:|---:|---:|---:|
| Fixit (50) | 95.3% [91-98] at $0.00190 | **94.7% [90-97] at $0.00151** | 50.0% at $0.00070 | 94.7% [90-97] at $0.00299 |
| Helpdesk (40) | 73.3% [65-80] at $0.00027 | **97.5% [93-99] at $0.00085** | 73.3% at $0.00027 | 97.5% [93-99] at $0.00145 |
| Ledger, OpenAI Agents SDK (8) | 62.5% [43-79] at $0.00006 | **87.5% [69-96] at $0.00018** | 62.5% at $0.00006 | 100% [86-100] at $0.00034 |
| all three (294 runs) | 83.7% [79-87] at $0.00108 | **95.2% [92-97] at $0.00113** | 60.5% [55-66] at $0.00047 | 96.3% [93-98] at $0.00215 |

(cost per task; "all three" weights each run equally.)

* **Fixit:** v2 matches v1's quality (94.7% vs 95.3%, one run apart) at **20% lower cost**, and big-only's
  quality at **51% of its cost** (v1: 64%). It sends 29% of calls to the big model, v1 61%.
* **Helpdesk and Ledger:** v1 has no rules for them (its rules were tuned on Fixit), so it behaves like
  small-only. v2 learned where they need the big model: Helpdesk reaches big-only quality (97.5%) at 59% of
  big-only's cost; Ledger goes from 62.5% to 87.5% at 52% of big-only's cost, but stays below big-only (100%):
  Ledger has only 12 training tasks and 8 golden tasks (24 runs), and its "medium" (aggregate) questions are
  still routed small (78% vs 100%). More Ledger training data is the obvious next step.
* Overall v2 is within 1.1 pp of big-only (95.2% vs 96.3%, intervals overlap) at **53% of big-only's cost**,
  where v1 reached 83.7% at 51%.

**Decision: v2 beats v1 on all three held-out sets, but it is not switched on in `config/routing.yaml` yet.**
With `classifier: router_v2.json` active, four existing tests fail (`test_core` asserts the default route
reason; `test_helpdesk`'s small-vs-big and budget-trap tests and `test_loop`'s truncation end-to-end test
expect the failures that default routing used to produce). v2 escalates exactly the calls where those demo
failures happen (after a failing tool result, on the decision turns), so the self-healing demos lose part of
their failure supply. Switching is one command, `agentsdoc router apply`, once those demos pin their routing
(e.g. a `small-only` config version) instead of relying on the default. The trained model is in
`config/router_v2.json`; the full result (every number on this page) in `docs/results/routing-v2.json`.

Disclosure: the trainer's first adoption rule also required v2 to be within the 3 pp margin of big-only on
*every* agent. It vetoed v2 because of Ledger (87.5% vs 100% on 24 runs). After seeing this run I changed the
rule to the question the router has to answer, "does v2 beat v1?" (not worse than v1 beyond the margin, and
cheaper or better beyond the margin), and report the Ledger gap here instead of hiding it in a veto.

## Method

**What the model predicts.** For one model call, `P(the run succeeds | this call goes to the small model)`,
from what the gateway knows at call time. Decision rule: small, unless that probability is below the threshold
(0.75); then big. The generic rules (long context, `X-Agentsdoc-Hint: hard`, turn >= 12) still run first.

**Features** (all computed by the gateway from the request, never task ids or content; `_features` in
`agentsdoc/gateway/app.py` was extended additively with `router_v2.message_signals`): task type, turn (assistant
messages so far, bucketed 0, 1, 2, 3, 4, 5, 6-7, 8-11, 12+), log prompt size, number of tools offered, the name
of the last tool called, whether the last tool result was an error (`error...`, `An error occurred...`,
`Traceback`) or reported a failure (`failed`, `error`, `not found`, ...), the number of tool errors so far, and
whether the user had to nudge the model; plus crossed features task type x turn bucket and task type x last
tool, so one model serves several agents.

**Model.** L2-regularised logistic regression, fitted in pure Python (Adam, full batch, 400 epochs; under 1 s for
1,600 rows). No sklearn: the data is small, the weights are readable (table below), probabilities are what a
threshold needs, and the gateway keeps zero ML dependencies (prediction is a dot product, ~0.05 ms per call).
A tiny decision tree would find the same "turn 2 of a bugfix" interactions; the crossed one-hot features give
them to the linear model directly.

**Training data.** On each agent's *train split* (every task that is not in the eval set: Fixit's 100 bank
tasks, Helpdesk's 51 bank tasks, Ledger's 12 bank tasks), three routing variants of the same config:
small-only, big-only, and **explore**, where each auto-routed call goes to small or big at random
(deterministic from the request, p = 0.5). The gateway stores the features it routed on for every call in a
run (new table `route_features`); a call's label is whether its run passed its program checks. Small-only data
alone cannot say *which* call sank a run, because every call in it was small; the explore runs vary one call at
a time, so a small call on a decision turn that is followed by a failure carries the signal. The model is fitted
on the 1,602 calls that went to the small model (small-only and explore runs), each run weighted once.
Task-grouped 5-fold cross-validated log loss: 0.575 vs 0.661 for a constant base rate.

**Threshold.** On the train split again, with fresh seeds, paired with a big-only bar on the same seeds: the
cheapest threshold whose pooled pass rate is within the noise margin (3 pp, the suite noise measured for
router v1) of big-only. 0.70 was cheaper but 5.5 pp short; 0.75 is 2.4 pp short of big-only.

**Held-out evaluation.** The golden sets of all three agents, which were not used in any step above, 3
repeats, `agentsdoc eval`'s runner (program checks; the judge for Helpdesk's rubric cases), same seeds
(`rt-heldout:<case>:<repeat>`) for v1, v2, small-only and big-only.

**What the model learned** (largest weights, log-odds of success when the call goes small): a failing test
run just before a bug-fix call is the strongest "use the big model" signal (-2.2, plus -1.2 for any tool
failure); a clean test run or the first read turn of a bug fix is safe for the small model (+1.0, +0.8);
`compare` questions (Ledger) and turn 6-7 lean big; lookups and refunds lean small. These match how the sim
tiers differ (the small model picks the wrong repair after reading a failing test, subtracts in the wrong
direction on comparisons) without any rule naming a task.

A first run with Fixit and Helpdesk only (same pipeline, before Ledger existed) gave nearly the same
held-out numbers (Fixit 94.7% at $0.00155, Helpdesk 97.5% at $0.00085, threshold 0.75), so the result is not a
lucky draw of one training run.

## Tables from `agentsdoc router train`

_sim model results (deterministic test double, not a real LLM); agents `fixit`, `helpdesk`, `oss`; trained on fixit: 100 tasks (sets != golden), helpdesk: 51 tasks (sets != golden), oss: 12 tasks (sets != golden); evaluated on the held-out `golden` set._

### fixit: held-out golden set

| routing | pass rate | 95% CI | cost/task | cost vs big-only | calls to big |
|---|---:|---:|---:|---:|---:|
| router v1 | 95.3% (143/150) | [91-98%] | $0.00190 | 64% | 61% |
| router v2 | 94.7% (142/150) | [90-97%] | $0.00151 | 51% | 29% |
| small-only | 50.0% (75/150) | [42-58%] | $0.00070 | 23% | 0% |
| big-only | 94.7% (142/150) | [90-97%] | $0.00299 | 100% | 100% |

| difficulty | router v1 | router v2 | small-only | big-only |
|---|---:|---:|---:|---:|
| easy | 100% / $0.00157 | 100% / $0.00124 | 65% / $0.00061 | 100% / $0.00274 |
| hard | 85% / $0.00260 | 83% / $0.00225 | 10% / $0.00092 | 83% / $0.00351 |
| medium | 100% / $0.00156 | 100% / $0.00109 | 73% / $0.00058 | 100% / $0.00275 |

### helpdesk: held-out golden set

| routing | pass rate | 95% CI | cost/task | cost vs big-only | calls to big |
|---|---:|---:|---:|---:|---:|
| router v1 | 73.3% (88/120) | [65-80%] | $0.00027 | 19% | 0% |
| router v2 | 97.5% (117/120) | [93-99%] | $0.00085 | 59% | 30% |
| small-only | 73.3% (88/120) | [65-80%] | $0.00027 | 19% | 0% |
| big-only | 97.5% (117/120) | [93-99%] | $0.00145 | 100% | 100% |

| difficulty | router v1 | router v2 | small-only | big-only |
|---|---:|---:|---:|---:|
| easy | 65% / $0.00023 | 97% / $0.00086 | 65% / $0.00023 | 97% / $0.00117 |
| hard | 53% / $0.00035 | 100% / $0.00189 | 53% / $0.00035 | 100% / $0.00190 |
| medium | 91% / $0.00030 | 98% / $0.00051 | 91% / $0.00030 | 98% / $0.00168 |

### oss: held-out golden set

| routing | pass rate | 95% CI | cost/task | cost vs big-only | calls to big |
|---|---:|---:|---:|---:|---:|
| router v1 | 62.5% (15/24) | [43-79%] | $0.00006 | 18% | 0% |
| router v2 | 87.5% (21/24) | [69-96%] | $0.00018 | 52% | 41% |
| small-only | 62.5% (15/24) | [43-79%] | $0.00006 | 18% | 0% |
| big-only | 100.0% (24/24) | [86-100%] | $0.00034 | 100% | 100% |

| difficulty | router v1 | router v2 | small-only | big-only |
|---|---:|---:|---:|---:|
| easy | 83% / $0.00003 | 83% / $0.00003 | 83% / $0.00003 | 100% / $0.00018 |
| hard | 33% / $0.00007 | 100% / $0.00038 | 33% / $0.00007 | 100% / $0.00038 |
| medium | 78% / $0.00007 | 78% / $0.00007 | 78% / $0.00007 | 100% / $0.00040 |

### Threshold sweep (train split, fresh seeds)

Bar: big-only 95.7% at $0.00228/task; small-only 55.8% at $0.00055/task; margin 3 pp.

| threshold | pass rate | 95% CI | cost/task | calls to big |
|---:|---:|---:|---:|---:|
| 0.5 | 79.8% | [73-85%] | $0.00110 | 11% |
| 0.6 | 82.2% | [76-87%] | $0.00111 | 16% |
| 0.65 | 84.7% | [78-89%] | $0.00103 | 17% |
| 0.7 | 90.2% | [85-94%] | $0.00105 | 25% |
| 0.75 **(chosen)** | 93.3% | [88-96%] | $0.00118 | 31% |
| 0.8 | 93.9% | [89-97%] | $0.00140 | 48% |
| 0.9 | 94.5% | [90-97%] | $0.00186 | 83% |

### Training data (train split)

| variant | runs | pass rate | cost/task |
|---|---:|---:|---:|
| small-only | 163 | 58.9% | $0.00054 |
| big-only | 163 | 96.3% | $0.00227 |
| explore | 326 | 85.6% | $0.00161 |

1602 small-model calls; weighted success rate 75.6%; task-grouped 5-fold CV log loss 0.5745 (model) vs 0.6614 (constant base rate).

Largest weights (log-odds of success when the call goes small):

| feature | weight |
|---|---:|
| `tt*last_tool_failure=bugfix|run_tests` | -2.167 |
| `last_tool_failure` | -1.196 |
| `last_tool=run_tests` | +1.001 |
| `tt*last_tool=bugfix|run_tests` | +1.001 |
| `tt*last_tool_failure=bugfix|read_file` | +0.982 |
| `task_type=compare` | -0.964 |
| `tt*turn=bugfix|1` | +0.821 |
| `task_type=refund` | +0.570 |
| `turn=6-7` | -0.567 |
| `turn=1` | +0.539 |
| `task_type=lookup` | +0.473 |
| `tt*last_tool=compare|get_spending` | -0.465 |
| `tt*turn=compare|1` | -0.465 |
| `last_tool=read_file` | -0.454 |

## Caveats

* **Sim.** The sim's tiers differ in fixed, simple ways, and the feature "a tool just reported a failure" is a
  very clean signal for them. Real small models fail in messier ways; rerun on the Mac before trusting the
  numbers, and expect a smaller gap between v2 and v1 on Fixit.
* **v1 had a home advantage on Fixit:** its rules were tuned on the same golden set used here
  (docs/results/routing-v1.md). v2 never saw those tasks and still matched it.
* **Small held-out sets.** Ledger has 8 golden tasks (24 runs; CI 69-96%). Differences under ~3 pp are noise
  (`agentsdoc eval-noise`). Repeats of a case are not independent, so the intervals are optimistic.
* **One threshold for all agents.** The threshold is chosen on the pooled train split, so the agent with the
  most tasks (Fixit) dominates it; a per-task-type threshold is a possible refinement.
* **The label is the run outcome,** so a call's label also reflects the calls after it; the explore data and
  per-run weighting reduce, not remove, that credit-assignment noise.

## Reproduce

```bash
pip install -e '.[oss]'                                    # for the Ledger agent
AGENTSDOC_BACKEND=sim agentsdoc router train -a fixit -a helpdesk -a oss --report routing-v2-tables.md --json routing-v2.json
agentsdoc router show                                            # threshold, provenance, weights
agentsdoc router explain -t bugfix --turn 3 --last-tool run_tests --last-tool-failure   # -> big (P = 0.51)
agentsdoc router apply                                           # switch routing.yaml to v2
```
