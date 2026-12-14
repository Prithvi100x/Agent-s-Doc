# ADR 0003: Router v2 is a pure-Python logistic regression trained on eval results

* Status: accepted (trained; not yet switched on by default, see below)
* Date: 2026-12

## Context

Router v1 is hand-written rules on generic request features (task type, turn, prompt size, hint header). It was
tuned on Fixit and does nothing for other agents. The plan calls for a small classifier learned from eval data.

## Decision

Per model call, predict P(the run succeeds | this call goes to the small model) from features the gateway sees at
call time (task type, turn bucket, prompt size, tools offered, last tool, tool errors so far, crossed features),
never task ids or content. Use the small model unless that probability is below a threshold chosen by
`agentsdoc router train`. The model is **L2-regularised logistic regression fitted and evaluated in pure Python**,
stored as JSON (`config/router_v2.json`), so it is versioned like any config.

Rejected: **a big model deciding every route** (adds cost and latency to every call, defeating the point);
**scikit-learn or gradient-boosted trees** (an ML dependency in the gateway for a few thousand rows and ~100
sparse features; explicit crossed features capture what a shallow tree would, and the weights stay readable).

## Consequences

* Routing adds microseconds and no dependency.
* On held-out golden sets (sim): 95.2% pass at 53% of big-only's cost, where v1 reached 83.7% (all three agents).
* Not switched on by default yet: four tests and the self-healing demos rely on failures that default routing
  produces. `agentsdoc router apply` switches it once the demos pin their routing. Retrain on real data before
  trusting it.
