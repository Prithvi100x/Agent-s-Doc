"""Humans in charge: who may ship a gated fix, and how.

Tiered policy (the plan's table; thresholds in settings_kv["approvals:policy"], a table the
investigator's DB role cannot write; this file is on the gate's protected-path list):

  config     within limits (only routing.yaml, every model alias in the allowed list)
                                                  -> no approval: auto-release through canary
             anything else                        -> needs approval
  prompt     needs approval until the agent has a track record (N promoted prompt releases);
             after that, small diffs (<= max_lines changed lines) auto-release
  guardrail  loosening a rule (removed pattern, higher budget, weaker action) -> ALWAYS approval;
             tightening only -> auto-release through canary (it was gated)
  code       ALWAYS approval, as a pull request (a local branch + commit; pushed and opened with
             `gh` when a GitHub remote and gh are available, otherwise the exact command is printed)

Only a human can approve: approve() and reject() take the decider from git config user.name
or $USER, refuse system identities, and refuse to run inside the investigator process. The
loop and the investigator never call approve() (tests assert it); auto-release for allowed
config is a separate, policy-checked path (auto_release) recorded as decision "auto".

start_release() is the one small place that hands an approved config/prompt/guardrail fix
to release control: a releases row at canary 5% (the Phase 4 controller steps it up or
rolls it back).
"""
from __future__ import annotations

import difflib
import getpass
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

from agentsdoc import db, versioning
from agentsdoc.config import repo_root
from agentsdoc.db import schema
from agentsdoc.evals import gate as gate_mod

KV_POLICY = "approvals:policy"
DEFAULT_POLICY: dict[str, Any] = {
    "auto_config_models": ["small", "big"],   # aliases a config change may route to without approval
    "prompt_track_record": 3,                  # promoted prompt releases before small prompt diffs auto-release
    "prompt_auto_max_lines": 6,                # "small diff" for prompts
    "canary_percent": 5,
}
SYSTEM_IDENTITIES = {"", "agentsdoc", "agentsdoc-loop", "agentsdoc-investigator", "investigator", "agentsdoc-policy", "system", "bot",
                     "github-actions", "github-actions[bot]"}
PR_REPO_ENV = "AGENTSDOC_PR_REPO"

P, A, REL = schema.fix_proposals, schema.approvals, schema.releases


class ApprovalError(RuntimeError):
    pass


@dataclass
class Decision:
    needs_approval: bool
    tier: str
    reason: str


# ---------------------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------------------
def policy_settings() -> dict[str, Any]:
    with db.engine().connect() as c:
        row = c.execute(select(schema.settings_kv.c.value).where(schema.settings_kv.c.key == KV_POLICY)).first()
    out = dict(DEFAULT_POLICY)
    if row and isinstance(row[0], dict):
        out.update({k: v for k, v in row[0].items() if k in DEFAULT_POLICY})
    return out


def _routing_aliases(text: str) -> set[str]:
    cfg = yaml.safe_load(text or "") or {}
    out = {str(cfg.get("default"))} if cfg.get("default") else set()
    for r in cfg.get("rules") or []:
        if isinstance(r, dict) and r.get("use"):
            out.add(str(r["use"]))
    return out


def _changed_lines(old: str, new: str) -> int:
    return sum(1 for ln in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="")
               if ln[:1] in "+-" and not ln.startswith(("+++", "---")))


def _prompt_track_record(agent: str) -> int:
    """Promoted releases of prompt proposals for this agent."""
    with db.engine().connect() as c:
        rows = c.execute(select(P.c.type, schema.incidents.c.agent)
                         .select_from(REL.join(P, REL.c.proposal_id == P.c.id)
                                      .join(schema.incidents, schema.incidents.c.id == P.c.incident_id))
                         .where(REL.c.status == "promoted", P.c.type == "prompt")).all()
    return sum(1 for _t, a in rows if a == agent)


def decide(proposal: dict, agent: str) -> Decision:
    pol = policy_settings()
    ptype = proposal["type"]
    if ptype == "code":
        return Decision(True, "code", "code changes always need a human, as a pull request")
    changes, _ = gate_mod.proposal_changes(proposal)
    base = versioning.load_files(proposal["base_version"]) if proposal.get("base_version") else {}
    if ptype == "config":
        allowed = set(pol["auto_config_models"])
        paths = set(changes or {})
        if paths != {"routing.yaml"}:
            return Decision(True, "config", f"config change outside routing.yaml ({sorted(paths)})")
        used = _routing_aliases(changes["routing.yaml"])
        extra = used - allowed
        if extra:
            return Decision(True, "config", f"routes to model(s) outside the allowed list: {sorted(extra)}")
        return Decision(False, "config", f"config change within limits (models {sorted(used)} are in the allowed list)")
    if ptype == "guardrail":
        loose = gate_mod.guardrail_loosenings(base.get("guardrails.yaml", ""), (changes or {}).get("guardrails.yaml", ""))
        if loose:
            return Decision(True, "guardrail", "loosens a guardrail: " + "; ".join(loose))
        return Decision(False, "guardrail", "tightens guardrails only")
    if ptype == "prompt":
        record = _prompt_track_record(agent)
        lines = sum(_changed_lines(base.get(p, ""), t) for p, t in (changes or {}).items())
        if record >= int(pol["prompt_track_record"]) and lines <= int(pol["prompt_auto_max_lines"]):
            return Decision(False, "prompt", f"small prompt diff ({lines} lines) and a track record of {record} "
                                             "promoted prompt releases")
        return Decision(True, "prompt", f"prompt changes need approval until a track record of "
                                        f"{pol['prompt_track_record']} promoted prompt releases (now {record}; "
                                        f"diff {lines} lines)")
    return Decision(True, ptype, "unknown type: needs a human")


# ---------------------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------------------
def human_identity() -> str:
    """The person deciding: git config user.name, else $USER / the login name."""
    name = ""
    if shutil.which("git"):
        try:
            p = subprocess.run(["git", "config", "user.name"], capture_output=True, text=True, timeout=5,
                               cwd=repo_root())
            name = p.stdout.strip()
        except Exception:  # noqa: BLE001
            name = ""
    if not name:
        name = os.environ.get("USER") or os.environ.get("USERNAME") or ""
    if not name:
        try:
            name = getpass.getuser()
        except Exception:  # noqa: BLE001
            name = ""
    return name


def _check_human(decided_by: str | None) -> str:
    if os.environ.get("AGENTSDOC_PROCESS_ROLE") == "investigator":
        raise ApprovalError("the investigator process can never approve or reject proposals")
    who = (decided_by if decided_by is not None else human_identity()).strip()
    if who.lower() in SYSTEM_IDENTITIES:
        raise ApprovalError(f"approvals need a human identity (git config user.name or $USER); got {who!r}")
    return who


# ---------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------
def _proposal(proposal_id: str) -> dict:
    try:
        return gate_mod.get_proposal(proposal_id)
    except gate_mod.GateError as e:
        raise ApprovalError(str(e)) from None


def _agent(proposal: dict) -> str:
    with db.engine().connect() as c:
        row = c.execute(select(schema.incidents.c.agent).where(schema.incidents.c.id == proposal["incident_id"])).first()
    if row is None:
        raise ApprovalError(f"proposal {proposal['id'][:8]} points at an unknown incident")
    return row[0]


def _record(c, proposal_id: str, decision: str, who: str, reason: str | None) -> None:
    c.execute(A.insert().values(proposal_id=proposal_id, decision=decision, decided_by=who, reason=reason,
                                created_at=db.now()))


# ---------------------------------------------------------------------------------------
# After the gate: route a passing proposal
# ---------------------------------------------------------------------------------------
def route(proposal_id: str) -> dict:
    """Called after a gate pass. Sets needs_approval; auto-releases what the policy allows;
    opens a pull request for code. Never approves on a human's behalf."""
    prop = _proposal(proposal_id)
    if prop["status"] != "gate_passed":
        raise ApprovalError(f"proposal {prop['id'][:8]} is {prop['status']}, not gate_passed")
    agent = _agent(prop)
    d = decide(prop, agent)
    with db.engine().begin() as c:
        c.execute(P.update().where(P.c.id == prop["id"]).values(needs_approval=d.needs_approval))
    out: dict[str, Any] = {"proposal_id": prop["id"], "needs_approval": d.needs_approval, "tier": d.tier,
                           "reason": d.reason}
    if prop["type"] == "code":
        out["pr"] = open_pull_request(prop["id"])
    elif not d.needs_approval:
        out["release_id"] = auto_release(prop["id"])
    return out


def auto_release(proposal_id: str) -> str:
    """Release without a human, ONLY when the policy says no approval is needed."""
    prop = _proposal(proposal_id)
    if prop["status"] != "gate_passed":
        raise ApprovalError(f"proposal {prop['id'][:8]} is {prop['status']}, not gate_passed")
    d = decide(prop, _agent(prop))
    if d.needs_approval:
        raise ApprovalError(f"proposal {prop['id'][:8]} needs a human approval: {d.reason}")
    _release_preflight(prop, _agent(prop))
    with db.engine().begin() as c:
        _record(c, prop["id"], "auto", "agentsdoc-policy", d.reason)
        c.execute(P.update().where(P.c.id == prop["id"]).values(status="approved", needs_approval=False))
    return start_release(prop["id"], started_by="agentsdoc-policy")


# ---------------------------------------------------------------------------------------
# Human decisions (CLI only)
# ---------------------------------------------------------------------------------------
def approve(proposal_id: str, reason: str, decided_by: str | None = None) -> dict:
    """A human approves a gated proposal. Non-code: start the canary release. Code: make sure
    the pull request exists (merging it is the release)."""
    if not reason or not reason.strip():
        raise ApprovalError("an approval needs a reason")
    who = _check_human(decided_by)
    prop = _proposal(proposal_id)
    if prop["status"] != "gate_passed":
        raise ApprovalError(f"only proposals that passed the gate can be approved; {prop['id'][:8]} is "
                            f"{prop['status']}" + (f" ({'; '.join(prop['gate_reasons'] or [])})"
                                                   if prop["status"] == "gate_failed" else ""))
    if prop["type"] != "code":
        _release_preflight(prop, _agent(prop))   # fail before recording anything
    with db.engine().begin() as c:
        _record(c, prop["id"], "approve", who, reason.strip())
        c.execute(P.update().where(P.c.id == prop["id"]).values(status="approved"))
    out: dict[str, Any] = {"proposal_id": prop["id"], "decided_by": who}
    if prop["type"] == "code":
        out["pr"] = open_pull_request(prop["id"]) if not prop.get("pr_url") else {"pr_url": prop["pr_url"]}
    else:
        out["release_id"] = start_release(prop["id"], started_by=who)
    return out


def reject(proposal_id: str, reason: str, decided_by: str | None = None) -> dict:
    if not reason or not reason.strip():
        raise ApprovalError("a rejection needs a reason")
    who = _check_human(decided_by)
    prop = _proposal(proposal_id)
    if prop["status"] in ("released", "rolled_back"):
        raise ApprovalError(f"proposal {prop['id'][:8]} is already {prop['status']}; roll back the release instead")
    with db.engine().begin() as c:
        _record(c, prop["id"], "reject", who, reason.strip())
        c.execute(P.update().where(P.c.id == prop["id"]).values(status="rejected"))
    return {"proposal_id": prop["id"], "decided_by": who}


def history(proposal_id: str) -> list[dict]:
    with db.engine().connect() as c:
        return [dict(r) for r in c.execute(select(A).where(A.c.proposal_id == proposal_id).order_by(A.c.id)).mappings()]


# ---------------------------------------------------------------------------------------
# Release hand-off (Phase 4's controller takes it from here)
# ---------------------------------------------------------------------------------------
def start_release(proposal_id: str, started_by: str = "agentsdoc", canary_percent: int | None = None) -> str:
    """Create the canary release for an approved config/prompt/guardrail proposal."""
    prop = _proposal(proposal_id)
    if prop["type"] == "code":
        raise ApprovalError("code fixes ship by merging their pull request, not through a config canary")
    if prop["status"] != "approved":
        raise ApprovalError(f"proposal {prop['id'][:8]} is {prop['status']}, not approved")
    agent = _agent(prop)
    live = _release_preflight(prop, agent)
    pct = int(canary_percent if canary_percent is not None else policy_settings()["canary_percent"])
    rid = db.new_id()
    now = db.now()
    with db.engine().begin() as c:
        c.execute(REL.insert().values(
            id=rid, agent=agent, proposal_id=prop["id"], baseline_version=live,
            candidate_version=prop["candidate_version"], canary_percent=pct, status="active",
            step_history=[{"percent": pct, "at": now.isoformat(), "by": started_by, "note": "canary started"}],
            metrics_snapshot=None, outcome_reason=None, created_at=now, updated_at=now))
        c.execute(schema.incidents.update().where(schema.incidents.c.id == prop["incident_id"]).values(status="fixing"))
    return rid


def _release_preflight(prop: dict, agent: str) -> str:
    """Checks that must hold before a release can start. Returns the live version."""
    if not prop.get("candidate_version"):
        raise ApprovalError(f"proposal {prop['id'][:8]} has no candidate config version")
    live = versioning.active_version(agent)
    if prop.get("base_version") and live != prop["base_version"]:
        raise ApprovalError(f"the live config for {agent} changed since the proposal was gated "
                            f"({prop['base_version']} -> {live}); re-run the gate on a fresh proposal")
    with db.engine().connect() as c:
        busy = c.execute(select(REL.c.id).where(REL.c.agent == agent, REL.c.status == "active")).first()
    if busy:
        raise ApprovalError(f"{agent} already has an active release {busy[0][:8]}; finish it first")
    return live


# ---------------------------------------------------------------------------------------
# Pull requests for code fixes
# ---------------------------------------------------------------------------------------
def _git(args: list[str], cwd: Path, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=120,
                       env={**os.environ, **(env or {})})
    if check and p.returncode != 0:
        raise ApprovalError(f"git {' '.join(args[:3])} failed: {(p.stderr or p.stdout).strip()[:400]}")
    return p


def open_pull_request(proposal_id: str) -> dict:
    """Commit the patch on a new local branch (via a temporary worktree, so the working tree
    and HEAD are untouched); push and open a PR with gh when possible. Stores pr_url."""
    prop = _proposal(proposal_id)
    if prop["type"] != "code":
        raise ApprovalError("only code proposals become pull requests")
    if prop.get("pr_url"):
        return {"pr_url": prop["pr_url"], "branch": prop["pr_url"].split(":", 1)[-1] if prop["pr_url"].startswith(
            "local-branch:") else None, "command": None}
    _, patch = gate_mod.proposal_changes(prop)
    repo = Path(os.environ.get(PR_REPO_ENV) or repo_root())
    if not shutil.which("git") or _git(["rev-parse", "--is-inside-work-tree"], repo, check=False).returncode != 0:
        raise ApprovalError(f"{repo} is not a git repository; cannot open a pull request")
    branch = f"agentsdoc/fix-{prop['id'][:8]}"
    title = f"agentsdoc: {prop['cause'][:60].rstrip()} (fix {prop['id'][:8]})"
    body = (f"Automated fix proposal {prop['id']} for incident {prop['incident_id']}.\n\n"
            f"Cause: {prop['cause']}\n\nExpected effect: {prop['expected_effect']}\n\nRisk: {prop['risk']}\n\n"
            f"Gate verdict: {prop.get('gate_verdict')} ({(prop.get('gate_scores') or {}).get('model_note', '')})\n"
            "Review and merge to ship; record the decision with `agentsdoc approve` / `agentsdoc reject`.")
    author = {"GIT_AUTHOR_NAME": "agentsdoc-investigator", "GIT_AUTHOR_EMAIL": "agentsdoc-investigator@localhost",
              "GIT_COMMITTER_NAME": "agentsdoc-investigator", "GIT_COMMITTER_EMAIL": "agentsdoc-investigator@localhost"}
    with tempfile.TemporaryDirectory(prefix="agentsdoc-pr-") as td:
        wt = Path(td) / "wt"
        if _git(["rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"], repo, check=False).returncode == 0:
            raise ApprovalError(f"branch {branch} already exists in {repo}")
        _git(["worktree", "add", "-q", "-b", branch, str(wt), "HEAD"], repo)
        try:
            pf = Path(td) / "fix.patch"
            pf.write_text(patch if patch.endswith("\n") else patch + "\n")
            ap = _git(["apply", "--whitespace=nowarn", str(pf)], wt, check=False)
            if ap.returncode != 0:
                raise ApprovalError(f"the patch does not apply to {repo} HEAD (commit pending local changes first?): "
                                    f"{(ap.stderr or ap.stdout).strip()[:300]}")
            _git(["add", "-A"], wt)
            _git(["commit", "-q", "-m", title, "-m", body], wt, env=author)
            commit = _git(["rev-parse", "--short=12", "HEAD"], wt).stdout.strip()
        finally:
            _git(["worktree", "remove", "--force", str(wt)], repo, check=False)
    pr_url, command = None, None
    has_remote = _git(["remote", "get-url", "origin"], repo, check=False).returncode == 0
    if has_remote and shutil.which("gh") and subprocess.run(["gh", "auth", "status"], capture_output=True,
                                                             timeout=30).returncode == 0:
        push = _git(["push", "-u", "origin", branch], repo, check=False)
        if push.returncode == 0:
            pr = subprocess.run(["gh", "pr", "create", "--head", branch, "--title", title, "--body", body],
                                cwd=repo, capture_output=True, text=True, timeout=120)
            if pr.returncode == 0:
                pr_url = pr.stdout.strip().splitlines()[-1]
    if pr_url is None:
        command = (f"git -C {repo} push -u origin {branch} && gh pr create --head {branch} "
                   f"--title {_shq(title)} --body {_shq(body)}")
    stored = pr_url or f"local-branch:{branch}@{commit}"
    with db.engine().begin() as c:
        c.execute(P.update().where(P.c.id == prop["id"]).values(pr_url=stored))
    return {"pr_url": pr_url, "branch": branch, "commit": commit, "stored": stored, "command": command}


def _shq(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"
