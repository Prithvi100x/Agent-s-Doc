"""Release control: which config version a run gets.

pick_version() is called by the SDK at the start of every run. If the agent has an
active canary release, a stable hash of the run id sends canary_percent of runs to
the candidate version; the rest get the baseline.
"""
from __future__ import annotations

import hashlib

from sqlalchemy import select

from mend import db, versioning
from mend.db import schema


def active_release(agent: str) -> dict | None:
    t = schema.releases
    with db.engine().connect() as c:
        row = c.execute(select(t).where(t.c.agent == agent, t.c.status == "active")
                        .order_by(t.c.created_at.desc())).mappings().first()
    return dict(row) if row else None


def bucket(run_id: str) -> int:
    return int(hashlib.sha256(run_id.encode()).hexdigest()[:8], 16) % 100


def pick_version(agent: str, run_id: str) -> tuple[str, str]:
    """Return (version, arm) where arm is "baseline" or "canary"."""
    rel = active_release(agent)
    if rel and bucket(run_id) < int(rel["canary_percent"] or 0):
        return rel["candidate_version"], "canary"
    if rel:
        return rel["baseline_version"], "baseline"
    return versioning.active_version(agent), "baseline"
