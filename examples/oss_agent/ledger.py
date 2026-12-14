"""The data and task bank for the OSS-framework example agent ("Ledger").

Ledger answers questions about a household's monthly spending with three tools
(list_categories, get_spending, calculate). The data is fixed and small so that every task
has an exact numeric answer that a program check can verify.

Task types (used by the router as X-Agentsdoc-Task-Type):
    lookup     one value                       "How much did we spend on dining in 2026-03?"
    aggregate  a sum of several values         "Total for groceries and transport in 2026-02?"
    compare    a difference between two values "How much more on utilities in 2026-04 than 2026-01?"
"""
from __future__ import annotations

import ast
import operator

MONTHS = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]

# USD, per category per month (fixed sample data, not real).
SPENDING: dict[str, list[float]] = {
    "groceries":     [412.30, 389.75, 455.10, 401.20, 437.85, 420.40],
    "rent":          [1450.00, 1450.00, 1450.00, 1450.00, 1495.00, 1495.00],
    "transport":     [96.40, 112.80, 88.25, 130.10, 104.60, 99.95],
    "dining":        [184.20, 142.65, 210.90, 175.35, 198.10, 230.45],
    "utilities":     [168.90, 175.20, 151.35, 139.80, 122.45, 118.70],
    "entertainment": [59.99, 84.50, 45.00, 120.25, 66.75, 92.30],
}
BUDGETS = {"groceries": 425.0, "rent": 1500.0, "transport": 110.0, "dining": 180.0, "utilities": 160.0,
           "entertainment": 80.0}

CHECKS = ["answer_correct", "grounded"]


def spending(category: str, month: str) -> float:
    cat = category.strip().lower()
    if cat not in SPENDING:
        raise KeyError(f"unknown category {category!r}; known: {', '.join(SPENDING)}")
    if month not in MONTHS:
        raise KeyError(f"no data for month {month!r}; months with data: {MONTHS[0]} to {MONTHS[-1]}")
    return SPENDING[cat][MONTHS.index(month)]


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expression: str) -> float:
    """Evaluate + - * / and parentheses on numbers only (no names, no calls)."""
    if not isinstance(expression, str) or len(expression) > 300:
        raise ValueError("expression must be a short string")

    def ev(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("only numbers and + - * / ( ) are allowed")
    return round(ev(ast.parse(expression.replace(",", ""), mode="eval")), 2)


# (id, set, task_type, question, needed [(category, month)], op) ; op: "one" | "sum" | "diff" (b - a)
_TASKS = [
    ("dining-mar", "golden", "lookup", "How much did we spend on dining in 2026-03?", [("dining", "2026-03")], "one"),
    ("rent-may", "golden", "lookup", "What did rent cost in 2026-05?", [("rent", "2026-05")], "one"),
    ("groc-transport-feb", "golden", "aggregate",
     "What was the total spent on groceries and transport in 2026-02?",
     [("groceries", "2026-02"), ("transport", "2026-02")], "sum"),
    ("dining-q1", "golden", "aggregate", "What did we spend on dining in total over 2026-01, 2026-02 and 2026-03?",
     [("dining", "2026-01"), ("dining", "2026-02"), ("dining", "2026-03")], "sum"),
    ("fun-food-jun", "golden", "aggregate",
     "Add up entertainment, dining and groceries for 2026-06: what is the total?",
     [("entertainment", "2026-06"), ("dining", "2026-06"), ("groceries", "2026-06")], "sum"),
    ("util-jan-apr", "golden", "compare",
     "By how much did utilities spending change from 2026-01 to 2026-04? (later minus earlier)",
     [("utilities", "2026-01"), ("utilities", "2026-04")], "diff"),
    ("ent-feb-apr", "golden", "compare",
     "By how much did entertainment spending change from 2026-02 to 2026-04? (later minus earlier)",
     [("entertainment", "2026-02"), ("entertainment", "2026-04")], "diff"),
    ("transport-mar-apr", "golden", "compare",
     "By how much did transport spending change from 2026-03 to 2026-04? (later minus earlier)",
     [("transport", "2026-03"), ("transport", "2026-04")], "diff"),
    ("groc-jan", "bank", "lookup", "How much did we spend on groceries in 2026-01?", [("groceries", "2026-01")], "one"),
    ("util-jun", "bank", "lookup", "What was the utilities bill in 2026-06?", [("utilities", "2026-06")], "one"),
    ("ent-mar", "bank", "lookup", "How much went to entertainment in 2026-03?", [("entertainment", "2026-03")], "one"),
    ("transport-jan", "bank", "lookup", "How much did we spend on transport in 2026-01?", [("transport", "2026-01")],
     "one"),
    ("rent-util-mar", "bank", "aggregate", "What was the total spent on rent and utilities in 2026-03?",
     [("rent", "2026-03"), ("utilities", "2026-03")], "sum"),
    ("groc-q2", "bank", "aggregate", "What did we spend on groceries in total over 2026-04, 2026-05 and 2026-06?",
     [("groceries", "2026-04"), ("groceries", "2026-05"), ("groceries", "2026-06")], "sum"),
    ("transport-dining-may", "bank", "aggregate", "What was the total spent on transport and dining in 2026-05?",
     [("transport", "2026-05"), ("dining", "2026-05")], "sum"),
    ("ent-h1", "bank", "aggregate",
     "Add up entertainment for 2026-01, 2026-02, 2026-03 and 2026-04: what is the total?",
     [("entertainment", m) for m in MONTHS[:4]], "sum"),
    ("dining-jan-jun", "bank", "compare",
     "By how much did dining spending change from 2026-01 to 2026-06? (later minus earlier)",
     [("dining", "2026-01"), ("dining", "2026-06")], "diff"),
    ("rent-apr-may", "bank", "compare",
     "By how much did rent change from 2026-04 to 2026-05? (later minus earlier)",
     [("rent", "2026-04"), ("rent", "2026-05")], "diff"),
    ("groc-mar-apr", "bank", "compare",
     "By how much did groceries spending change from 2026-03 to 2026-04? (later minus earlier)",
     [("groceries", "2026-03"), ("groceries", "2026-04")], "diff"),
    ("util-feb-may", "bank", "compare",
     "By how much did utilities spending change from 2026-02 to 2026-05? (later minus earlier)",
     [("utilities", "2026-02"), ("utilities", "2026-05")], "diff"),
]


def expected(needed: list[tuple[str, str]], op: str) -> float:
    vals = [spending(c, m) for c, m in needed]
    if op == "one":
        return round(vals[0], 2)
    if op == "sum":
        return round(sum(vals), 2)
    if op == "diff":
        return round(vals[1] - vals[0], 2)
    raise ValueError(op)


def load_tasks(sets: list[str] | None = None, tags: list[str] | None = None) -> list[dict]:
    """The Ledger task bank in the format documented in agentsdoc/agents.py."""
    out = []
    for tid, set_name, ttype, question, needed, op in _TASKS:
        task = {"id": f"oss/{tid}", "agent": "oss", "task_type": ttype,
                "input": {"question": question},
                "grading": {"answer": expected(needed, op), "needed": [list(x) for x in needed]},
                "checks": list(CHECKS), "rubric": None, "set": set_name, "hint": None,
                "tags": [ttype], "difficulty": {"lookup": "easy", "aggregate": "medium", "compare": "hard"}[ttype]}
        out.append(task)
    if sets:
        out = [t for t in out if t["set"] in sets]
    if tags:
        out = [t for t in out if all(g in t["tags"] for g in tags)]
    return out


def get_task(task_id: str) -> dict:
    want = task_id if task_id.startswith("oss/") else "oss/" + task_id
    for t in load_tasks():
        if t["id"] == want:
            return t
    raise KeyError(f"no Ledger task {task_id!r}")
