"""What the investigator is allowed to see about an incident.

Built by the main process (read-only queries) and handed to the investigator as data:
  incident      title, signal, symptom, counts
  eval_cases    the incident's own CONFIRMED regression cases (inputs only). Never holdout
                cases, never quarantined ones (they may still be placed in the holdout set),
                never other incidents' cases.
  traces        summaries of up to N failing runs: task, status, checks, output, tool calls
                with (shortened) outputs, model-call stats. Runs that became holdout or
                still-quarantined cases are left out, so a holdout input never leaks.
  config        READ-ONLY copies of the agent's prompts, routing.yaml and guardrails.yaml at
                the base version (contents only; the investigator gets no file handles)
  code          the agent module's source, so it can propose a patch as a diff
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import select

from agentsdoc import agents, db, versioning
from agentsdoc.config import repo_root
from agentsdoc.db import as_utc, schema
from agentsdoc.detector.signals import task_text

MAX_TRACES = 5
MAX_TOOL_CALLS = 30
TOOL_OUTPUT_CHARS = 900


def _short(text: Any, limit: int) -> str | None:
    if text is None:
        return None
    s = text if isinstance(text, str) else json.dumps(text, default=str)
    if len(s) <= limit:
        return s
    head = int(limit * 0.6)
    tail = limit - head
    return s[:head] + f"\n...[{len(s) - limit} characters omitted]...\n" + s[-tail:]


def trace_summary(c, run: dict) -> dict:
    tcs = c.execute(select(schema.tool_calls).where(schema.tool_calls.c.run_id == run["id"])
                    .order_by(schema.tool_calls.c.id)).mappings().all()
    lcs = c.execute(select(schema.llm_calls).where(schema.llm_calls.c.run_id == run["id"])
                    .order_by(schema.llm_calls.c.id)).mappings().all()
    models: dict[str, int] = {}
    reasons: list[str] = []
    for lc in lcs:
        models[lc["model"]] = models.get(lc["model"], 0) + 1
        r = (lc["route_reason"] or "").split(";chaos:")[0]   # the investigator does not get the chaos answer key
        if r and r not in reasons:
            reasons.append(r)
    return {
        "run_id": run["id"], "task_id": run.get("task_id"), "task_type": run.get("task_type"),
        "task": _short(task_text(run.get("task_input")), 1500), "version": run.get("version"),
        "status": run["status"], "error": (f"{run['error_type']}: {run['error']}" if run.get("error_type") else None),
        "checks": {k: {"passed": v.get("passed"), "detail": _short(v.get("detail"), 300)}
                   for k, v in (run.get("checks") or {}).items() if isinstance(v, dict)},
        "output": _short(run.get("output"), 600), "cost_usd": run.get("cost_usd"),
        "latency_ms": run.get("latency_ms"), "steps": run.get("steps"), "user_note": run.get("user_note"),
        "tool_calls": [{"step": t["step"], "tool": t["tool"], "args": _short(t["args"], 200), "status": t["status"],
                        "error": _short(t["error"], 300), "output": _short(t["output_preview"], TOOL_OUTPUT_CHARS)}
                       for t in tcs[:MAX_TOOL_CALLS]],
        "tool_calls_omitted": max(0, len(tcs) - MAX_TOOL_CALLS),
        "llm_calls": {"count": len(lcs), "models": models, "route_reasons": reasons[:8],
                      "input_tokens": sum(int(x["input_tokens"] or 0) for x in lcs),
                      "output_tokens": sum(int(x["output_tokens"] or 0) for x in lcs)},
    }


def agent_source(agent: str) -> dict[str, str]:
    """{repo-relative path: text} of the agent module (the file run_task lives in)."""
    try:
        mod = agents.get(agent)
    except Exception:  # noqa: BLE001
        return {}
    f = Path(mod.__file__).resolve()
    try:
        rel = f.relative_to(repo_root().resolve()).as_posix()
    except ValueError:
        rel = agents.AGENTS[agent].replace(".", "/") + ".py"
    return {rel: f.read_text()}


def agent_config(agent: str, version: str) -> dict[str, str]:
    files = versioning.load_files(version)
    return {k: v for k, v in sorted(files.items())
            if k.startswith(f"prompts/{agent}/") or k in ("routing.yaml", "guardrails.yaml")}


def build(incident_id: str, max_traces: int = MAX_TRACES, base_version: str | None = None) -> dict:
    from agentsdoc import detector
    inc = detector.get_incident(incident_id)
    if inc is None:
        raise KeyError(f"unknown incident {incident_id}")
    agent = inc["agent"]
    version = base_version or versioning.active_version(agent)
    t = schema.eval_cases
    with db.engine().connect() as c:
        agent_cases = [dict(r) for r in c.execute(select(t).where(t.c.agent == agent)).mappings()]
        hidden_runs = {r["source_run_id"] for r in agent_cases if r.get("source_run_id")
                       and (r["set"] == "holdout" or r["status"] == "quarantined")}
        own = [r for r in agent_cases if r.get("incident_id") == inc["id"] and r["set"] == "regression"
               and r["status"] == "active" and not r.get("variant_of")]
        run_ids = [x for (x,) in c.execute(select(schema.incident_runs.c.run_id)
                                           .where(schema.incident_runs.c.incident_id == inc["id"]))]
        runs = [dict(r) for r in c.execute(select(schema.runs).where(schema.runs.c.id.in_(run_ids))).mappings()] \
            if run_ids else []
        runs = [r for r in runs if r["id"] not in hidden_runs]
        own_runs = {r["source_run_id"] for r in own}
        runs.sort(key=lambda r: (r["id"] not in own_runs, -(as_utc(r["ended_at"]) or as_utc(r["started_at"])).timestamp()))
        traces = [trace_summary(c, r) for r in runs[:max_traces]]
    details = inc.get("details") or {}
    return {
        "incident": {"id": inc["id"], "title": inc["title"], "agent": agent, "task_type": inc.get("task_type"),
                     "signal": inc["signal"], "run_count": inc["run_count"], "symptom": details.get("symptom"),
                     "task_ids_seen": len(details.get("task_ids") or []),
                     "first_seen": str(inc["first_seen"]), "last_seen": str(inc["last_seen"])},
        "eval_cases": [{"id": r["id"], "set": r["set"], "input": r["input"], "checks": r["checks"]} for r in own],
        "traces": traces,
        "config": agent_config(agent, version),
        "code": agent_source(agent),
        "base_version": version,
        "max_proposals": 3,
    }
