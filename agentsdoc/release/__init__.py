"""Release control: which config version a run gets.

Canary split
------------
pick_version() is called by the SDK at the start of every run. If the agent has an
active release, a stable hash of the run id sends canary_percent of runs to the
candidate version (arm "canary"); the rest get the baseline (arm "baseline"). The SDK
writes both onto the runs row (runs.version, runs.arm) and sends them to the gateway on
every model call as X-Agentsdoc-Version / X-Agentsdoc-Arm.

Why the split happens at run start and not per gateway request: a config version is
more than routing. The agent loads its system prompt (run.prompt("fixit/system")) and
other config from the version before its first model call, and every later call in the
run must use that same version, or one run would mix two prompts and its result could
be blamed on neither. So the run is the unit of the split; the gateway does not re-pick.
It *honours* the run's choice (routing config and budgets come from X-Agentsdoc-Version) and
*validates* it (validate_headers below): an unknown version or arm is refused, and a
"canary" request must carry the candidate version of one of the agent's releases.
A run that started on the canary keeps its version to the end even if the release is
rolled back meanwhile; only new runs see the rollback.

Arms (runs.arm, String(16)):
  baseline         live traffic on the current version (also outside any release)
  canary           live traffic on a release's candidate
  pinned           a caller pinned the version (evals, manual runs)
  shadow-baseline  shadow replay (agentsdoc.release.shadow) on the baseline
  shadow-canary    shadow replay on the candidate

The controller that steps canaries up, promotes and rolls back lives in
agentsdoc.release.controller; shadow replay in agentsdoc.release.shadow.
"""
from __future__ import annotations

import hashlib
import threading

from sqlalchemy import select

from agentsdoc import db, versioning
from agentsdoc.db import schema

ARM_BASELINE, ARM_CANARY, ARM_PINNED = "baseline", "canary", "pinned"
ARM_SHADOW_BASELINE, ARM_SHADOW_CANARY = "shadow-baseline", "shadow-canary"
KNOWN_ARMS = (ARM_BASELINE, ARM_CANARY, ARM_PINNED, ARM_SHADOW_BASELINE, ARM_SHADOW_CANARY)
CANDIDATE_ARMS = (ARM_CANARY,)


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
        return rel["candidate_version"], ARM_CANARY
    if rel:
        return rel["baseline_version"], ARM_BASELINE
    return versioning.active_version(agent), ARM_BASELINE


# ---------------------------------------------------------------------------------------
# Gateway-side validation of the run's choice
# ---------------------------------------------------------------------------------------
_known_lock = threading.Lock()
_known_versions: set[tuple[str, str]] = set()          # (db_url, version)
_known_candidates: set[tuple[str, str, str]] = set()   # (db_url, agent, version)


def _db_key() -> str:
    from agentsdoc.config import settings
    return settings().db_url


def _version_exists(version: str) -> bool:
    key = (_db_key(), version)
    if key in _known_versions:
        return True
    with db.engine().connect() as c:
        ok = c.execute(select(schema.config_versions.c.id).where(schema.config_versions.c.id == version)).first()
    if ok:
        with _known_lock:
            _known_versions.add(key)
    return bool(ok)


def _is_candidate(agent: str, version: str) -> bool:
    key = (_db_key(), agent, version)
    if key in _known_candidates:
        return True
    t = schema.releases
    with db.engine().connect() as c:
        ok = c.execute(select(t.c.id).where(t.c.agent == agent, t.c.candidate_version == version).limit(1)).first()
    if ok:
        with _known_lock:
            _known_candidates.add(key)
    return bool(ok)


def validate_headers(agent: str | None, version: str | None, arm: str | None) -> str | None:
    """Check a model call's X-Agentsdoc-Agent / X-Agentsdoc-Version / X-Agentsdoc-Arm. Returns an error
    message, or None when the call is consistent.

    * arm must be empty (a call outside a run) or one of KNOWN_ARMS;
    * a version, when given, must be a registered config version;
    * a canary call must carry the candidate version of one of the agent's releases (any
      status: in-flight runs keep their version after a rollback). Shadow arms only need a
      registered version (a shadow replay may compare versions before a release exists).
    Positive answers are cached, so the check costs a DB query only the first time.
    """
    arm = (arm or "").strip()
    if arm and arm not in KNOWN_ARMS:
        return f"unknown X-Agentsdoc-Arm {arm!r}; expected one of {', '.join(KNOWN_ARMS)}"
    if version and not _version_exists(version):
        return f"unknown X-Agentsdoc-Version {version!r}: not a registered config version"
    if arm in CANDIDATE_ARMS:
        if not version:
            return f"X-Agentsdoc-Arm {arm!r} needs an X-Agentsdoc-Version"
        if not agent:
            return f"X-Agentsdoc-Arm {arm!r} needs an X-Agentsdoc-Agent"
        if not _is_candidate(agent, version):
            return f"X-Agentsdoc-Arm {arm!r} but version {version} is not the candidate of any release of {agent!r}"
    return None
