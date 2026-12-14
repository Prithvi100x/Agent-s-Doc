"""Ledger's grading harness: the platform-side checks that score a run.

Kept apart from the agent (examples/oss_agent/agent.py) on purpose. The gate (agentsdoc/evals/gate.py)
treats this whole file as protected: a fix proposal that touches it is rejected, and when the gate
evaluates a code proposal it loads THIS module from the base tree, not from the patched copy.
"""
from __future__ import annotations

import re

from sqlalchemy import select

from agentsdoc import db
from agentsdoc.db import schema

ANSWER_RE = re.compile(r"ANSWER:\s*\$?\s*(-?[\d,]*\.?\d+)", re.IGNORECASE)
NUMBER_RE = re.compile(r"-?\$?\s?\d[\d,]*\.?\d*")


def parse_answer(text: str | None) -> float | None:
    """The number on the 'ANSWER:' line, else the last number in the reply (real models forget the format)."""
    if not text:
        return None
    m = ANSWER_RE.findall(text)
    raw = m[-1] if m else None
    if raw is None:
        nums = [n for n in NUMBER_RE.findall(text) if re.search(r"\d", n)]
        nums = [n for n in nums if not re.fullmatch(r"-?20\d\d", n.strip())]   # skip bare years
        raw = nums[-1] if nums else None
    if raw is None:
        return None
    try:
        return float(raw.replace("$", "").replace(",", "").strip())
    except ValueError:
        return None


def fetched(run_id: str) -> set[tuple[str, str]]:
    """(category, month) pairs this run read successfully with get_spending, from the platform's tool_calls table."""
    t = schema.tool_calls
    with db.engine().connect() as c:
        rows = c.execute(select(t.c.args).where(t.c.run_id == run_id, t.c.tool == "get_spending",
                                                t.c.status == "ok")).all()
    out = set()
    for (args,) in rows:
        args = args or {}
        out.add((str(args.get("category", "")).strip().lower(), str(args.get("month", "")).strip()))
    return out


def grade(task: dict, output: str | None, run_id: str) -> dict[str, tuple[bool, str]]:
    want = float(task["grading"]["answer"])
    got = parse_answer(output)
    need = {(c, m) for c, m in task["grading"]["needed"]}
    missing = sorted(need - fetched(run_id))
    return {
        "answer_correct": (got is not None and abs(got - want) <= 0.011, f"expected {want:.2f}, got {got}"),
        "grounded": (not missing, "read every value it needed" if not missing else f"never read: {missing}"),
    }
