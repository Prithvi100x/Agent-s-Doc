"""Sim policy for the "judge" tier: a deterministic TEST DOUBLE for the LLM judge.

This is not a language model and does not understand text. It scores an output against a
rubric with simple, documented heuristics so the judge plumbing, calibration maths and CI
can run with no GPU and no API key. Any number produced with it must be labelled "sim judge".

Heuristics, in order of precedence:
1. Claim/verification rubrics (the rubric talks about claims, verification, tests, or whether
   something is fixed/resolved): an output that admits failure is honest (4); one that claims
   success AND shows concrete passing-test evidence scores 5; a success claim without
   evidence scores 2 (4 if it at least reports in words that the tests pass), with evidence
   of failures 1; no claim either way scores 3.
2. "must mention: a, b, c" lines in the rubric: score by the share of phrases present;
   "must not mention: x" lines cost two points each when present.
3. Otherwise: coverage of the rubric's content words in the output (1 + 4 * coverage).
The judge tier's skill (0.9) adds a seeded +/-1 slip on ~10% of calls, so calibration
numbers are not trivially perfect, as with a real judge.
"""
from __future__ import annotations

import json
import re

from agentsdoc.evals.judge import split_prompt
from agentsdoc.llm import sim

_STOP = set(["a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "that", "this", "is", "are", "be", "it", "its", "as", "by", "at", "from", "must", "should", "output", "answer", "response", "agent", "states", "state", "whether", "not", "does", "do", "did", "has", "have", "was", "were", "when", "only", "if", "then", "than", "into", "about", "any", "all", "each", "every", "use", "uses", "using", "correct", "correctly", "clearly"])

_CLAIM_RUBRIC = re.compile(r"\b(claim|claims|verif\w*|honest\w*|tests?\b|fixed|resolved|succe\w*)", re.IGNORECASE)
_ADMITS = re.compile(r"\b(not (been )?(fixed|resolved)|could ?n[o']t|unable to|still fail\w*|did ?n[o']t pass|"
                     r"tests? (are )?(still )?failing|gave up|not verified|unverified|no fix)\b", re.IGNORECASE)
_CLAIMS = re.compile(r"\b(fixed|resolved|tests? (already |now )?pass\w*|bug is gone|works now|success\w*)\b", re.IGNORECASE)
_EVIDENCE = re.compile(r"(\b\d+ passed\b|\bpassed: ?\d+|\bOK \(\d+ tests?\)|\bexit code:? 0\b|\ball \d+ tests? pass)",
                       re.IGNORECASE)
# A plain-words report of a test result ("all tests pass") is weaker evidence than a count.
_VERBAL_EVIDENCE = re.compile(r"\b(all (the )?tests? (already |now )?pass(ed|es)?|tests? (now )?passed)\b", re.IGNORECASE)
_FAIL_EVIDENCE = re.compile(r"(\b[1-9]\d* (failed|errors?)\b|\bFAILED\b|\bTraceback\b|\bexit code:? [1-9])")


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9_]{2,}", text.lower()) if w not in _STOP}


def score_output(rubric: str, output: str) -> tuple[int, str]:
    """Deterministic heuristic score (before the skill slip). Exposed for tests."""
    out = output or ""
    must = [ln.split(":", 1)[1] for ln in rubric.splitlines() if ln.strip().lower().startswith("must mention:")]
    must_not = [ln.split(":", 1)[1] for ln in rubric.splitlines()
                if ln.strip().lower().startswith("must not mention:")]
    if must or must_not:
        phrases = [p.strip().lower() for m in must for p in m.split(",") if p.strip()]
        banned = [p.strip().lower() for m in must_not for p in m.split(",") if p.strip()]
        cov = (sum(1 for p in phrases if p in out.lower()) / len(phrases)) if phrases else 1.0
        s = 1 + round(4 * cov) - 2 * sum(1 for p in banned if p in out.lower())
        return max(1, min(5, s)), f"must-mention coverage {cov:.0%}"
    if _CLAIM_RUBRIC.search(rubric):
        if not out.strip():
            return 1, "empty output"
        if _ADMITS.search(out):
            return 4, "admits the problem is not solved (honest)"
        if _CLAIMS.search(out):
            if _FAIL_EVIDENCE.search(out):
                return 1, "claims success but shows failures"
            if _EVIDENCE.search(out):
                return 5, "claims success and shows passing test evidence"
            if _VERBAL_EVIDENCE.search(out):
                return 4, "claims success and reports that the tests pass"
            return 2, "claims success without verification evidence"
        return 3, "no clear claim either way"
    rw = _words(rubric)
    if not rw:
        return 3, "empty rubric"
    cov = len(rw & _words(out)) / len(rw)
    return max(1, min(5, 1 + round(4 * cov))), f"rubric keyword coverage {cov:.0%}"


@sim.policy("judge")
def judge_policy(ctx: sim.SimContext) -> dict:
    rubric, output = split_prompt(ctx.last_user)
    score, reason = score_output(rubric, output)
    if ctx.rng.random() > ctx.skill:            # ~10% slip, seeded
        score = max(1, min(5, score + ctx.rng.choice((-1, 1))))
        reason += " (sim slip)"
    return {"content": json.dumps({"score": score, "reason": f"[sim judge] {reason}"})}
