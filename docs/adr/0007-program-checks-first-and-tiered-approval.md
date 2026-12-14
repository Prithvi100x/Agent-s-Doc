# ADR 0007: Program checks before LLM judges; tiered human approval

* Status: accepted
* Date: 2026-12

## Context

The eval suite is the referee of a system that changes itself. A referee that can be flattered, or a system that
can approve its own changes, makes every other number meaningless.

## Decision

* **Scoring:** program checks first (tests pass, compiles, diff in scope, claim matches a fresh test run, no
  refund without a valid order). An LLM judge only where no program check exists, with a written rubric, blind to
  the fix and its rationale, from a different model family than the agents, and calibrated on hand labels
  (kappa below 0.6 means fix the rubric first).
* **Autonomy:** tiered by risk. Config changes inside an allowed list auto-release through a canary; prompt
  changes need approval until they have a track record; loosening a guardrail and any code change always need a
  human; code arrives as a pull request. The system never approves its own change and cannot edit the eval suite,
  gate thresholds or approval rules (enforced by a DB role and protected paths).

Rejected: **LLM judge only** (cheap, easy to fool); **fully automatic** (unsafe); **fully manual** (no different
from a dashboard).

## Consequences

* The sim judge calibration (agreement 42%, kappa 0.09) did not block anything, because Fixit's honesty is decided
  by a program check.
* The failure-report rehearsal showed a gap: "config within the allowed models" auto-released a +64% cost fix when
  the cost limit was switched off. Proposed follow-up: auto-release should also require the measured cost change
  to be within the limit.
