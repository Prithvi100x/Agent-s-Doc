# ADR 0001: Local-first models; a deterministic sim test double for CI and tests

* Status: accepted
* Date: 2026-12

## Context

Agent's Doc must cost nothing and run on a 16 GB MacBook Air. Free hosted model tiers change their limits and model
lists often. GitHub's free runners have no GPU, so a local model there runs a few tokens per second. Unit tests
and the CI eval gate need to be fast and reproducible.

## Decision

* Every model alias (`small`, `big`, `judge`, `investigator`) is a fallback chain in `config/models.yaml` that
  **ends in a local Ollama model**. Free APIs (Groq, Cerebras, Gemini, GitHub Models, OpenRouter) are optional
  entries before it, used only when their key is set.
* Tests and the CI eval gate use `AGENTSDOC_BACKEND=sim`: a deterministic test double (`agentsdoc/llm/sim.py`) with
  per-agent policies and fixed tier skills, seeded per run. The `sim/*` chain entries are used only with that
  backend; with `ollama` or `local` they are dropped, so the sim is never a silent fallback for a real model (no
  reachable real model means HTTP 503 and a `agentsdoc doctor` FAIL that says what to fix).
* Every number produced with the sim says "sim" wherever it appears.

## Consequences

* The project works with zero accounts, and CI finishes in a few minutes.
* The CI gate catches config changes that hurt the behaviours the sim models (for example, removing "re-run the
  tests" from Fixit's prompt drops the smoke pass rate from 98.3% to 65.0%). It cannot catch regressions the sim
  does not model.
* All evidence so far is sim evidence; real-model numbers must come from the Mac (design doc, section 9).
