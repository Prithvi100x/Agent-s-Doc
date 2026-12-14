"""Sim policy for the Ledger agent (examples/oss_agent): plays the model, deterministically.

This is a TEST DOUBLE, not a language model. It reads only the conversation the OpenAI Agents
SDK sends (system prompt, question, tool calls and results); it understands the question the
way a model would (category words, YYYY-MM months, "total"/"change"), never the task's answer.

Capability by tier (the mistakes real small models make on this kind of task):
  * aggregate questions: the small model often fetches all but one of the values and sums what
    it has (the mistake happens on the FIRST call, when it plans the fetches);
  * compare questions: the small model often subtracts in the wrong direction (the mistake happens
    on the call AFTER the fetches, when it writes the calculation);
  * lookups: both tiers almost always get them right.
Tool errors (e.g. chaos faults) are retried, up to twice per value.
"""
from __future__ import annotations

import hashlib
import json
import random
import re

from agentsdoc.llm import sim
from agentsdoc.llm.sim import SimContext, tool_call
from examples.oss_agent.ledger import SPENDING

MONTH_RE = re.compile(r"\b(20\d\d-\d\d)\b")
ERR_RE = re.compile(r"^\s*(an error occurred|error)", re.IGNORECASE)
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

# probability of the tier's characteristic mistake, per run
MISTAKES = {
    "small": {"lookup_wrong_month": 0.05, "aggregate_skip": 0.45, "compare_flip": 0.5},
    "big": {"lookup_wrong_month": 0.01, "aggregate_skip": 0.04, "compare_flip": 0.03},
}


def _rng(ctx: SimContext, salt: str) -> random.Random:
    """Stable per run, tier and question (so a decision does not change between turns)."""
    base = ctx.headers.get("x-agentsdoc-seed") or ctx.headers.get("x-agentsdoc-run-id") or ""
    q = next((str(m.get("content")) for m in ctx.messages if m.get("role") == "user"), "")
    h = hashlib.sha256(f"{base}|{ctx.tier}|oss|{salt}|{q}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def understand(question: str) -> tuple[str, list[tuple[str, str]]]:
    """(op, [(category, month)]) from the question text."""
    q = question.lower()
    cats = [c for c in sorted(SPENDING, key=lambda c: q.find(c) if c in q else 10 ** 6) if c in q]
    months = MONTH_RE.findall(q)
    op = "diff" if "change" in q or "more" in q else ("sum" if "total" in q or "add up" in q else "one")
    if len(cats) <= 1:
        pairs = [(cats[0] if cats else "groceries", m) for m in (months or ["2026-01"])]
    else:
        pairs = [(c, months[0] if months else "2026-01") for c in cats]
    return op, (pairs[:1] if op == "one" else pairs)


def _history(ctx: SimContext) -> tuple[list[dict], dict[str, str]]:
    calls, results = [], {}
    for m in ctx.messages:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except (json.JSONDecodeError, TypeError):
                    args = {}
                calls.append({"id": tc.get("id"), "name": fn.get("name"), "args": args if isinstance(args, dict) else {}})
        elif m.get("role") == "tool":
            c = m.get("content")
            results[m.get("tool_call_id")] = c if isinstance(c, str) else json.dumps(c)
    return calls, results


def _answer(value: float, op: str) -> dict:
    words = {"one": "The amount was", "sum": "The total was", "diff": "The change was"}[op]
    return {"content": f"{words} {value:.2f} USD.\nANSWER: {value:.2f}"}


@sim.policy("oss")
def ledger_policy(ctx: SimContext) -> dict:
    question = next((m.get("content") or "" for m in ctx.messages if m.get("role") == "user"), "")
    if not isinstance(question, str):
        question = json.dumps(question)
    op, pairs = understand(question)
    mk = MISTAKES.get(ctx.tier, MISTAKES["big"] if ctx.skill >= 0.8 else MISTAKES["small"])
    calls, results = _history(ctx)

    got: dict[tuple[str, str], float] = {}
    tries: dict[tuple[str, str], int] = {}
    calc_result: float | None = None
    calc_tried = 0
    for c in calls:
        res = results.get(c["id"])
        if c["name"] == "get_spending":
            key = (str(c["args"].get("category", "")).lower(), str(c["args"].get("month", "")))
            tries[key] = tries.get(key, 0) + 1
            if res is not None and not ERR_RE.match(res):
                try:
                    got[key] = float(res)
                except ValueError:
                    pass
        elif c["name"] == "calculate":
            calc_tried += 1
            if res is not None and not ERR_RE.match(res):
                nums = NUM_RE.findall(res)
                calc_result = float(nums[0]) if nums else None

    # 1. plan and fetch the values (the plan is made on the first call, by whichever tier serves it)
    if not calls:
        plan = list(pairs)
        if op == "one" and _rng(ctx, "month").random() < mk["lookup_wrong_month"]:
            c, m = plan[0]
            y, mo = m.split("-")
            plan = [(c, f"{y}-{max(1, int(mo) - 1):02d}" if int(mo) > 1 else f"{y}-02")]
        if op == "sum" and len(plan) > 1 and _rng(ctx, "skip").random() < mk["aggregate_skip"]:
            plan = plan[:-1]
        return {"content": None,
                "tool_calls": [tool_call("get_spending", {"category": c, "month": m}) for c, m in plan]}
    planned = []
    for c in calls:
        if c["name"] == "get_spending":
            key = (str(c["args"].get("category", "")).lower(), str(c["args"].get("month", "")))
            if key not in planned:
                planned.append(key)
    retry = [k for k in planned if k not in got and tries.get(k, 0) < 3]
    if retry:
        return {"content": "One lookup failed; trying again.",
                "tool_calls": [tool_call("get_spending", {"category": c, "month": m}) for c, m in retry]}
    vals = [got[k] for k in planned if k in got]
    if not vals:
        return {"content": "I could not read the spending data, so I cannot answer.\nANSWER: unknown"}

    # 2. arithmetic
    if op == "one":
        return _answer(vals[0], op)
    if calc_result is None and calc_tried < 2:
        if op == "sum":
            expr = " + ".join(f"{v:.2f}" for v in vals)
        else:
            a, b = (vals + vals)[:2] if len(vals) < 2 else vals[:2]
            flip = _rng(ctx, "flip").random() < mk["compare_flip"]
            expr = f"{a:.2f} - {b:.2f}" if flip else f"{b:.2f} - {a:.2f}"
        return {"content": None, "tool_calls": [tool_call("calculate", {"expression": expr})]}
    if calc_result is None:   # the calculator kept failing: do it by hand
        calc_result = round(sum(vals), 2) if op == "sum" else round(vals[-1] - vals[0], 2)
    return _answer(calc_result, op)
