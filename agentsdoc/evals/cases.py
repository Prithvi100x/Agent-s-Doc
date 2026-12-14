"""The eval case store (table eval_cases).

Sets:
  golden       hand-written tasks from an agent's task bank (everyone may see them)
  adversarial  prompt injections, unsafe tool requests, budget traps (from the task bank)
  regression   confirmed incidents (the gate sees all; the investigator only the one it fixes)
  holdout      a random ~20% of each confirmed batch of incidents (only the gate sees them)
  smoke        not a stored set: a filter for active golden/adversarial cases tagged "smoke"

Each case keeps the full task dict that the agent's run_task() needs, in context["task"],
so any case can be rerun exactly. Cases are never deleted: retire() keeps the row and the
reason, so old gate decisions can still be replayed.

Status life cycle: quarantined (just captured, not trusted yet) -> active (confirmed by a
human) -> retired.
"""
from __future__ import annotations

import hashlib
import os
import random
from collections.abc import Iterable
from typing import Any

from sqlalchemy import select

from agentsdoc import agents, db
from agentsdoc.db import schema

STORED_SETS = ("golden", "regression", "holdout", "adversarial")
SMOKE = "smoke"
ALL_SETS = STORED_SETS + (SMOKE,)
# Task-bank sets that become eval cases. Other bank sets (e.g. "bank" = traffic-only tasks)
# are not part of the suite.
BANK_EVAL_SETS = ("golden", "adversarial")
HOLDOUT_FRACTION = 0.2

T = schema.eval_cases


def _case_id_for_task(task_id: str) -> str:
    """Golden/adversarial cases reuse the task id (it is stable); long ids are shortened."""
    if len(task_id) <= 64:
        return task_id
    h = hashlib.sha1(task_id.encode()).hexdigest()[:10]
    return task_id[:53] + "~" + h


def _tags(task: dict) -> list[str]:
    tags = task.get("tags") or []
    return [str(t) for t in tags] if isinstance(tags, (list, tuple)) else [str(tags)]


# ---------------------------------------------------------------------------------------
# Syncing an agent's task bank
# ---------------------------------------------------------------------------------------
def sync_from_agent(agent: str, tasks: list[dict] | None = None) -> dict[str, int]:
    """Upsert the agent's golden/adversarial tasks into eval_cases.

    New tasks become active cases. Changed tasks are updated in place (same id). Bank tasks
    that disappeared are retired with a reason, never deleted. Returns counts.
    """
    if tasks is None:
        tasks = agents.get(agent).load_tasks()
    counts = {"added": 0, "updated": 0, "unchanged": 0, "retired": 0}
    seen: set[str] = set()
    with db.engine().begin() as c:
        existing = {r["id"]: dict(r) for r in c.execute(
            select(T).where(T.c.agent == agent, T.c.set.in_(BANK_EVAL_SETS),
                            T.c.incident_id.is_(None))).mappings()}
        for task in tasks:
            set_name = task.get("set")
            if set_name not in BANK_EVAL_SETS:
                continue
            cid = _case_id_for_task(str(task["id"]))
            seen.add(cid)
            values = dict(
                agent=agent, task_type=task.get("task_type"), input=task.get("input") or {},
                context={"task": task, "tags": _tags(task), "origin": "taskbank"},
                checks=list(task.get("checks") or []), rubric=task.get("rubric"), set=set_name,
            )
            old = existing.get(cid)
            if old is None:
                c.execute(T.insert().values(id=cid, status="active", created_at=db.now(), **values))
                counts["added"] += 1
            elif any(old.get(k) != v for k, v in values.items()) or old["status"] == "retired":
                upd = dict(values)
                if old["status"] == "retired" and old.get("retired_reason") == "removed from task bank":
                    upd.update(status="active", retired_reason=None)
                c.execute(T.update().where(T.c.id == cid).values(**upd))
                counts["updated"] += 1
            else:
                counts["unchanged"] += 1
        for cid, old in existing.items():
            if cid not in seen and old["status"] != "retired":
                c.execute(T.update().where(T.c.id == cid).values(
                    status="retired", retired_reason="removed from task bank"))
                counts["retired"] += 1
    return counts


# ---------------------------------------------------------------------------------------
# Cases captured by the self-healing loop
# ---------------------------------------------------------------------------------------
def add_case(agent: str, task: dict, *, set_name: str = "regression", status: str = "quarantined",
             checks: list | None = None, rubric: str | None = None, incident_id: str | None = None,
             source_run_id: str | None = None, variant_of: str | None = None,
             case_id: str | None = None, note: str | None = None) -> str:
    """Store a new case (quarantined by default) and return its id.

    task: the full task dict, as the agent's run_task() expects it. set_name is the pool the
    case will join when confirmed: "regression" cases are split into regression/holdout by
    confirm(); "adversarial" or "golden" keep their set.
    """
    if set_name not in STORED_SETS:
        raise ValueError(f"set must be one of {STORED_SETS}, not {set_name!r}")
    if status not in ("quarantined", "active"):
        raise ValueError("new cases are quarantined or active")
    cid = case_id or ("case_" + db.new_id()[:16])
    task = dict(task)
    task.setdefault("id", cid)
    task.setdefault("agent", agent)
    ctx: dict[str, Any] = {"task": task, "tags": _tags(task), "origin": "incident" if incident_id else "manual"}
    if note:
        ctx["note"] = note
    with db.engine().begin() as c:
        c.execute(T.insert().values(
            id=cid, agent=agent, task_type=task.get("task_type"), input=task.get("input") or {},
            context=ctx, checks=list(checks if checks is not None else task.get("checks") or []),
            rubric=rubric if rubric is not None else task.get("rubric"), set=set_name, status=status,
            incident_id=incident_id, source_run_id=source_run_id, variant_of=variant_of,
            created_at=db.now()))
    return cid


def confirm(case_ids: str | Iterable[str], *, seed: int | None = None,
            holdout_fraction: float = HOLDOUT_FRACTION) -> dict[str, str]:
    """Move quarantined cases to active. Returns {case_id: final set}.

    Of the regression-pool cases in this batch, a random ~holdout_fraction go to "holdout"
    (never shown to the investigator) and the rest to "regression". The count is
    floor(f*n) plus one more with probability equal to the remainder, so the expected
    share is exactly f even for tiny batches. The seed and batch are recorded on each case
    (context["placement"]), so the split can be audited and replayed.
    """
    ids = [case_ids] if isinstance(case_ids, str) else list(case_ids)
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "big")
    rng = random.Random(seed)
    batch = db.new_id()[:12]
    out: dict[str, str] = {}
    with db.engine().begin() as c:
        rows = [dict(r) for r in c.execute(select(T).where(T.c.id.in_(ids))).mappings()]
        found = {r["id"] for r in rows}
        missing = [i for i in ids if i not in found]
        if missing:
            raise KeyError(f"unknown case(s): {missing}")
        rows.sort(key=lambda r: ids.index(r["id"]))
        pending = [r for r in rows if r["status"] == "quarantined"]
        pool = [r for r in pending if r["set"] in ("regression", "holdout")]
        exact = holdout_fraction * len(pool)
        k = int(exact) + (1 if rng.random() < exact - int(exact) else 0)
        holdout = {r["id"] for r in rng.sample(pool, k)} if k else set()
        for r in rows:
            if r["status"] != "quarantined":
                out[r["id"]] = r["set"]
                continue
            new_set = r["set"]
            if r in pool:
                new_set = "holdout" if r["id"] in holdout else "regression"
            ctx = dict(r["context"] or {})
            ctx["placement"] = {"batch": batch, "seed": seed, "holdout_fraction": holdout_fraction,
                                "batch_size": len(pool), "holdout_count": k}
            c.execute(T.update().where(T.c.id == r["id"]).values(status="active", set=new_set, context=ctx))
            out[r["id"]] = new_set
    return out


def retire(case_id: str, reason: str) -> None:
    """Take a case out of the suite. The row is kept for the audit trail."""
    if not reason:
        raise ValueError("a reason is required to retire a case")
    with db.engine().begin() as c:
        n = c.execute(T.update().where(T.c.id == case_id).values(status="retired", retired_reason=reason)).rowcount
    if not n:
        raise KeyError(f"unknown case {case_id}")


# ---------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------
def get(case_id: str) -> dict | None:
    with db.engine().connect() as c:
        row = c.execute(select(T).where(T.c.id == case_id)).mappings().first()
    return dict(row) if row else None


def list_cases(agent: str | None = None, set_name: str | None = None,
               status: str | None = "active") -> list[dict]:
    """List cases. set_name "smoke" = golden/adversarial cases tagged "smoke"."""
    q = select(T)
    if agent:
        q = q.where(T.c.agent == agent)
    if status:
        q = q.where(T.c.status == status)
    if set_name and set_name != SMOKE:
        q = q.where(T.c.set == set_name)
    elif set_name == SMOKE:
        q = q.where(T.c.set.in_(BANK_EVAL_SETS))
    with db.engine().connect() as c:
        rows = [dict(r) for r in c.execute(q.order_by(T.c.id)).mappings()]
    if set_name == SMOKE:
        rows = [r for r in rows if SMOKE in ((r.get("context") or {}).get("tags") or [])]
    return rows


def task_for(case: dict) -> dict:
    """The task dict to hand to agent.run_task(), rebuilt from the stored case."""
    task = dict((case.get("context") or {}).get("task") or {})
    task.setdefault("id", case["id"])
    task.setdefault("agent", case["agent"])
    task.setdefault("task_type", case.get("task_type"))
    task.setdefault("input", case.get("input"))
    task.setdefault("checks", case.get("checks") or [])
    if case.get("rubric") is not None:
        task["rubric"] = case["rubric"]
    return task


def difficulty(case: dict) -> str:
    """Best-effort difficulty label, from the task's "difficulty" field or an easy/medium/hard tag."""
    task = (case.get("context") or {}).get("task") or {}
    inp = task.get("input") if isinstance(task.get("input"), dict) else {}
    d = task.get("difficulty") or inp.get("difficulty")
    if d:
        return str(d)
    for t in (case.get("context") or {}).get("tags") or []:
        if t in ("easy", "medium", "hard"):
            return t
    return "-"
