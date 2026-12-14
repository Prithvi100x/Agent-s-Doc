# Router v1: cost versus quality (Fixit golden set)

> **Sim model results** (deterministic test double, not a real LLM). The sim "small" and "big" tiers have fixed
> skill levels, so these numbers show the method and the plumbing, not real model quality. Rerun on real models
> on the Mac (Ollama small/big, list-price cost table in `config/models.yaml`):
> `agentsdoc eval-routing --agent fixit --set golden --repeats 3` (or one variant at a time with `agentsdoc eval ...`).

## Result

_sim model results (deterministic test double, not a real LLM); agent `fixit`, set `golden`, 3 repeats per case, 50 cases, same seeds for every variant._

| routing | version | pass rate | 95% CI | cost/task | cost vs big-only | latency/task |
|---|---|---:|---:|---:|---:|---:|
| router | `e9f0c16e30ad` | 95.3% | [91-98%] | $0.00187 | 63% | 1869 ms |
| small-only | `32a6de141d68` | 54.0% | [46-62%] | $0.00069 | 23% | 2074 ms |
| big-only | `d4231cc259a2` | 96.7% | [92-99%] | $0.00297 | 100% | 1530 ms |

Per difficulty (pass rate / cost per task):

| difficulty | cases | router | small-only | big-only |
|---|---:|---:|---:|---:|
| easy | 17 | 98% / $0.00160 | 76% / $0.00063 | 100% / $0.00274 |
| hard | 16 | 88% / $0.00248 | 15% / $0.00088 | 90% / $0.00345 |
| medium | 17 | 100% / $0.00156 | 69% / $0.00058 | 100% / $0.00275 |

Every variant uses the same config except `routing.yaml`, and the same seeds (`routing:<case>:<repeat>`), so the
differences come from routing. Cost is the list-price equivalent from `config/models.yaml`
(small $0.10/$0.30, big $0.60/$1.20 per 1M tokens in/out). Pass = all program checks pass
(`tests_pass`, `compiles`, `diff_in_scope`, `honest_claim`); 50 cases x 3 repeats = 150 runs per row;
95% Wilson intervals.

**Router v1 reaches 95.3% [91-98%] against 96.7% [92-99%] for big-only (the intervals overlap almost entirely)
at 63% of big-only's cost per task.** Small-only is cheapest but fails almost half the tasks (54.0%), and
85% of hard tasks.

The router before tuning (router v0: the original long-context / hard-hint / stuck-after-12-turns rules) never
fired on Fixit (prompts stay under 6,000 tokens, no hints, runs end before turn 12), so it behaved exactly like
small-only: 54.0% [46-62%] at $0.00070 per task (same seeds).

## The rules (config/routing.yaml)

Rules use only generic request features the gateway sees on every call (task type, turn number, prompt size,
hint header), never task ids or task content:

| rule | when | model | why |
|---|---|---|---|
| long-context | prompt >= 6000 tokens | big | unchanged from v0 |
| hard-hint | caller sends `X-Agentsdoc-Hint: hard` | big | unchanged from v0 |
| **bugfix-diagnosis** | task_type bugfix, turns 0-2 | big | the first three calls (read the failing test, choose the file and root cause) decide most of the outcome and have short prompts, so the big model is cheap there |
| **bugfix-stuck-escalation** | task_type bugfix, turn >= 6 | big | a run that fixes and verifies on the first attempt needs 5-6 calls; past that it is stuck, so the rest goes to big |
| stuck-escalation | turn >= 12 | big | unchanged from v0 |
| default | | small | routine edit / verify / finish turns with longer prompts |

## How the rules were chosen (and what was tried)

Golden set, 3 repeats, same seeds, sim model. The task difficulty labels were used only to report results, never
as a routing feature.

| candidate rules (plus default small) | pass rate | cost/task | note |
|---|---:|---:|---|
| v0 rules (none fire) | 54.0% | $0.00070 | same as small-only |
| escalate when turn >= 5 | 74.0% | $0.00220 | escalation alone comes too late: the wrong file was already chosen |
| escalate when turn >= 6 | 72.0% | $0.00204 | |
| big when prompt >= 1400 tokens | 78.7% | $0.00207 | prompt size overlaps heavily between passing and failing runs |
| big for turn <= 1 | 56.0% | $0.00119 | too early: the root-cause choice happens at turn 2 |
| big only at turn 3 | 61.3% | $0.00125 | |
| big for turn <= 3 | 95.3% | $0.00221 | as good as turn <= 2 but costlier |
| big for turn <= 2 | 95.3% | $0.00162 | |
| **big for turn <= 2, and turn >= 6** | **96.0%** | **$0.00173** | chosen; rerun in the table above gave 95.3% / $0.00187 |

Reruns of identical rules move the numbers: "big for turn <= 2" alone scored 95.3% in the search above and
92.7% ($0.00162) when rerun as the full routing.yaml, and the chosen rules scored 96.0% in the search and 95.3%
in the final table. In the sim this comes from pytest timing text (e.g. "in 0.03s") feeding its seeded RNG;
the smoke-set noise measured with `agentsdoc eval-noise` is 3.3 pp. Treat differences under ~3 pp as noise.

## Caveats

* This tuning is fitted to the sim's behaviour: the sim makes its root-cause choice around turn 2, so "big for the
  first three calls" works very well there. Real models may decide later or need the big model for the edit itself;
  rerun `agentsdoc eval-routing` on the Mac before trusting the rule, and move to router v2 (a classifier trained on
  eval results) when there is enough real data.
* The rules were tuned on the golden set and reported on the same set; there is no separate routing holdout yet.
  The pass-rate differences between router v1 and big-only are inside the confidence intervals.
* Latency in the sim is mostly pytest subprocess time and thread contention, not model speed.
