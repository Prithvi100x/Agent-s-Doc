"""The investigator: incident + failing traces + read-only config and code -> up to 3 fix proposals.

    from agentsdoc import investigator
    res = investigator.investigate(incident_id)
    res.proposal_ids          # stored in fix_proposals with status "proposed"

The model call goes through the gateway as agent "investigator" (model alias
"investigator", source "investigator"), so it is traced and costed like any agent run.
Its reply must be JSON matching agentsdoc.investigator.schema; malformed proposals are dropped
before anything runs. For config/prompt/guardrail proposals, the main process then builds
and registers the candidate config version (versioning.apply_changes + register).

Privilege separation: when AGENTSDOC_INVESTIGATOR_DB_URL is set, the model-facing part runs in
a subprocess connected with that URL (the agentsdoc_investigator Postgres role: read all, write
only fix_proposals and its own run rows). Nothing here approves, gates or releases.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select

from agentsdoc import db, versioning
from agentsdoc.config import repo_root
from agentsdoc.db import schema as dbschema
from agentsdoc.investigator import evidence as evidence_mod
from agentsdoc.investigator.worker import ROLE_ENV, run_investigation

DB_URL_ENV = "AGENTSDOC_INVESTIGATOR_DB_URL"


class InvestigationError(RuntimeError):
    pass


@dataclass
class InvestigationResult:
    incident_id: str
    run_id: str | None = None
    proposal_ids: list[str] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    error: str | None = None
    isolated: bool = False   # ran under the restricted DB role in a subprocess


def investigate(incident_id: str, *, max_traces: int = evidence_mod.MAX_TRACES,
                timeout_s: float = 1800) -> InvestigationResult:
    from agentsdoc import detector
    inc = detector.get_incident(incident_id)
    if inc is None:
        raise InvestigationError(f"unknown incident {incident_id}")
    ev = evidence_mod.build(inc["id"], max_traces=max_traces)
    if not ev["traces"] and not ev["eval_cases"]:
        raise InvestigationError(f"incident {inc['id'][:8]} has no visible trace or confirmed case to investigate")
    url = os.environ.get(DB_URL_ENV)
    if url:
        raw = _run_isolated(ev, url, timeout_s)
    else:
        raw = run_investigation(ev)
    res = InvestigationResult(incident_id=inc["id"], run_id=raw.get("run_id"), proposal_ids=raw.get("proposal_ids", []),
                              rejected=raw.get("rejected", []), error=raw.get("error"), isolated=bool(url))
    for pid in res.proposal_ids:
        register_candidate(pid)
    return res


def _run_isolated(ev: dict, url: str, timeout_s: float) -> dict:
    env = dict(os.environ)
    env["AGENTSDOC_DB_URL"] = url
    env[ROLE_ENV] = "investigator"
    env.pop(DB_URL_ENV, None)
    root = str(repo_root())
    platform = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([root, platform] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])))
    from agentsdoc import agents
    job = {"evidence": ev, "agent_module": agents.AGENTS.get(ev["incident"]["agent"])}
    p = subprocess.run([sys.executable, "-m", "agentsdoc.investigator.worker"], input=json.dumps(job, default=str),
                       env=env, cwd=root, capture_output=True, text=True, timeout=timeout_s)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not lines:
        raise InvestigationError(f"investigator subprocess failed (exit {p.returncode}): {(p.stderr or p.stdout)[-1500:]}")
    return json.loads(lines[-1])


def register_candidate(proposal_id: str) -> str | None:
    """Main process (not the investigator role): build and register the candidate config version."""
    t = dbschema.fix_proposals
    with db.engine().connect() as c:
        p = c.execute(select(t).where(t.c.id == proposal_id)).mappings().first()
    if p is None or p["type"] == "code" or not isinstance(p["diff"], dict):
        return None
    if p["candidate_version"]:
        return p["candidate_version"]
    base = p["base_version"]
    files = versioning.apply_changes(versioning.load_files(base), dict(p["diff"]))
    vid = versioning.register(files, parent=base, note=f"proposal {proposal_id}")
    with db.engine().begin() as c:
        c.execute(t.update().where(t.c.id == proposal_id).values(candidate_version=vid))
    return vid


def list_proposals(incident_id: str | None = None, status: str | None = None) -> list[dict]:
    t = dbschema.fix_proposals
    q = select(t).order_by(t.c.created_at.desc(), t.c.id)
    if incident_id:
        q = q.where(t.c.incident_id.like(incident_id + "%"))
    if status:
        q = q.where(t.c.status == status)
    with db.engine().connect() as c:
        return [dict(r) for r in c.execute(q).mappings()]
