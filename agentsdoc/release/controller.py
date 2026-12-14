"""The release controller: step a canary up, promote it, or roll it back on its own.

    from agentsdoc.release import controller
    for res in controller.tick():          # every active release (or tick(release_id))
        print(res.text())

Every tick evaluates each active release from the runs table:

* live evidence: runs of the agent since the release started, split by runs.arm
  ("canary" on the candidate version vs "baseline" on the baseline version), from the
  live sources (real, traffic, replay; never eval, which pins versions). Metrics:
  failure rate (status != success), mean judge score where runs carry one, cost per
  task, latency.
* shadow evidence (agentsdoc.release.shadow): the last N real/traffic tasks replayed on BOTH
  versions with the same seed, compared pair by pair. Demo traffic is small, so a 5%
  canary alone rarely reaches significance; the paired replay supplies most of the
  statistical power early on. It is still synthetic evidence (replayed tasks, dry-run
  side effects), so live canary runs are required at every step as well.

Decision, in this order:
  abort     someone changed the live config of the agent in a file this release changes,
            or in the agent's own prompts; promoting would overwrite that change.
  rollback  the canary is clearly worse on failure rate (one-sided test p < alpha AND an
            absolute difference >= min_failure_effect, live or shadow), judge score
            (drop >= max_judge_drop with p < alpha), or cost (> +max_cost_increase with
            p < alpha). Optional: latency (max_latency_increase).
  step_up   enough canary runs at the current step (min_runs_per_step, or
            min_live_runs_with_shadow when the shadow replay has shadow_min_pairs pairs)
            and the canary is not worse (point estimates within not_worse_margin / cost
            and judge limits) -> next percent in `steps`.
  promote   the last step passed: versioning.set_active(agent, candidate), release
            "promoted", proposal "released", incident "fixed".
  wait      otherwise; the reason says what is missing.

Rollback sets the release "rolled_back" (canary 0%: new runs get the baseline), the
proposal "rolled_back" and the incident back to "open", with a human-readable
outcome_reason such as "canary failure rate 42% vs baseline 8% (fisher p=0.003) at 25%".
Every step is appended to releases.step_history with the metrics at that moment, and
releases.metrics_snapshot holds the latest evaluation (plus the shadow pairs).

Thresholds live in settings_kv["release:policy"] (a protected table: the investigator's
DB role cannot write it, and proposals cannot touch this file).
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import select

from agentsdoc import db, versioning
from agentsdoc.config import settings
from agentsdoc.db import as_utc, schema
from agentsdoc.release import ARM_BASELINE, ARM_CANARY, stats

KV_POLICY = "release:policy"
DEFAULT_POLICY: dict[str, Any] = {
    "steps": [5, 25, 50, 100],          # canary percent schedule; passing the last step promotes
    "min_runs_per_step": 20,            # live canary runs needed at a step to step up ...
    "min_live_runs_with_shadow": 5,     # ... or this many, when the shadow replay has shadow_min_pairs
    "shadow_tasks": 30,                 # tasks replayed on both versions per release (0 = off)
    "shadow_min_pairs": 20,
    "alpha": 0.05,                      # one-sided significance for "canary is worse"
    "min_runs_rollback": 10,            # live runs per arm before a live test may roll back
    "min_shadow_pairs_rollback": 10,    # shadow pairs before the paired test may roll back
    "min_failure_effect": 0.10,         # absolute failure-rate increase that counts as "clearly worse"
    "max_cost_increase": 0.25,          # +25% cost per task
    "min_judge_runs": 8,
    "max_judge_drop": 0.5,              # judge points (1-5 scale)
    "max_latency_increase": None,       # e.g. 0.5 for +50%; None = report only
    "not_worse_margin": 0.05,           # failure-rate point difference tolerated for a step-up
    "live_sources": ["real", "traffic", "replay"],
}
FINISHED = ("success", "failed", "error")
SYSTEM_ACTOR = "agentsdoc-release"
REL, R = schema.releases, schema.runs


class ReleaseError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------
# Policy (protected settings)
# ---------------------------------------------------------------------------------------
def policy() -> dict[str, Any]:
    with db.engine().connect() as c:
        row = c.execute(select(schema.settings_kv.c.value).where(schema.settings_kv.c.key == KV_POLICY)).first()
    out = dict(DEFAULT_POLICY)
    if row and isinstance(row[0], dict):
        out.update({k: v for k, v in row[0].items() if k in DEFAULT_POLICY})
    out["steps"] = sorted({int(s) for s in out["steps"] if 0 < int(s) <= 100}) or [100]
    return out


def set_policy(updates: dict[str, Any], decided_by: str | None = None) -> dict[str, Any]:
    """Change release thresholds. A human-only action (same identity rules as approvals)."""
    from agentsdoc.approvals import _check_human
    _check_human(decided_by)
    unknown = sorted(set(updates) - set(DEFAULT_POLICY))
    if unknown:
        raise ReleaseError(f"unknown release policy key(s): {unknown}; known: {sorted(DEFAULT_POLICY)}")
    with db.engine().begin() as c:
        row = c.execute(select(schema.settings_kv.c.value).where(schema.settings_kv.c.key == KV_POLICY)).first()
        cur = dict(row[0]) if row and isinstance(row[0], dict) else {}
        cur.update(updates)
        if row:
            c.execute(schema.settings_kv.update().where(schema.settings_kv.c.key == KV_POLICY).values(value=cur))
        else:
            c.execute(schema.settings_kv.insert().values(key=KV_POLICY, value=cur))
    return policy()


# ---------------------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------------------
@dataclass
class ArmStats:
    n: int = 0
    failures: int = 0
    costs: list[float] = field(default_factory=list)
    latencies: list[float] = field(default_factory=list)
    judge: list[float] = field(default_factory=list)

    def add(self, status: str, cost: float | None, latency: float | None, judge: float | None) -> None:
        self.n += 1
        self.failures += int(status != "success")
        self.costs.append(float(cost or 0.0))
        if latency is not None:
            self.latencies.append(float(latency))
        if judge is not None:
            self.judge.append(float(judge))

    @property
    def fail_rate(self) -> float:
        return self.failures / self.n if self.n else 0.0

    @property
    def ci(self) -> tuple[float, float]:
        return stats.wilson(self.failures, self.n)

    @property
    def mean_cost(self) -> float:
        return stats.mean(self.costs)

    @property
    def mean_latency(self) -> float:
        return stats.mean(self.latencies)

    @property
    def mean_judge(self) -> float | None:
        return stats.mean(self.judge) if self.judge else None

    def to_dict(self) -> dict[str, Any]:
        lo, hi = self.ci
        return {"n": self.n, "failures": self.failures, "fail_rate": round(self.fail_rate, 4),
                "fail_ci": [round(lo, 4), round(hi, 4)], "mean_cost": self.mean_cost,
                "mean_latency_ms": round(self.mean_latency, 1),
                "judge_n": len(self.judge),
                "mean_judge": round(self.mean_judge, 3) if self.mean_judge is not None else None}


def arm_stats(agent: str, version: str, arms: Iterable[str], since: datetime | None,
              sources: Iterable[str] | None = None) -> ArmStats:
    q = (select(R.c.status, R.c.cost_usd, R.c.latency_ms, R.c.judge_score)
         .where(R.c.agent == agent, R.c.version == version, R.c.arm.in_(list(arms)), R.c.status.in_(FINISHED)))
    if sources is not None:
        q = q.where(R.c.source.in_(list(sources)))
    if since is not None:
        q = q.where(R.c.started_at >= since)
    out = ArmStats()
    with db.engine().connect() as c:
        for row in c.execute(q):
            out.add(row[0], row[1], row[2], row[3])
    return out


@dataclass
class ShadowStats:
    pairs: int = 0
    baseline_failures: int = 0
    canary_failures: int = 0
    worse: int = 0            # only the canary failed
    better: int = 0           # only the baseline failed
    p_failure: float = 1.0    # exact one-sided McNemar
    baseline_cost: float = 0.0
    canary_cost: float = 0.0
    p_cost: float = 1.0       # paired t on cost differences
    baseline_latency: float = 0.0
    canary_latency: float = 0.0

    @property
    def baseline_rate(self) -> float:
        return self.baseline_failures / self.pairs if self.pairs else 0.0

    @property
    def canary_rate(self) -> float:
        return self.canary_failures / self.pairs if self.pairs else 0.0

    @property
    def cost_ratio(self) -> float | None:
        return self.canary_cost / self.baseline_cost if self.baseline_cost > 0 else None

    def to_dict(self) -> dict[str, Any]:
        return {"pairs": self.pairs, "baseline_failures": self.baseline_failures,
                "canary_failures": self.canary_failures, "only_canary_failed": self.worse,
                "only_baseline_failed": self.better, "p_failure": round(self.p_failure, 5),
                "baseline_cost": self.baseline_cost, "canary_cost": self.canary_cost,
                "p_cost": round(self.p_cost, 5), "baseline_latency_ms": round(self.baseline_latency, 1),
                "canary_latency_ms": round(self.canary_latency, 1)}


def shadow_stats(pairs: list[dict]) -> ShadowStats:
    """Compare stored shadow pairs ({task_id, baseline_run, canary_run}) by reading both runs."""
    ids = [p[k] for p in pairs for k in ("baseline_run", "canary_run") if p.get(k)]
    if not ids:
        return ShadowStats()
    rows: dict[str, dict] = {}
    with db.engine().connect() as c:
        for i in range(0, len(ids), 500):
            for r in c.execute(select(R.c.id, R.c.status, R.c.cost_usd, R.c.latency_ms)
                               .where(R.c.id.in_(ids[i:i + 500]))).mappings():
                rows[r["id"]] = dict(r)
    out = ShadowStats()
    cost_diffs: list[float] = []
    bc, cc, bl, cl = [], [], [], []
    for p in pairs:
        b, k = rows.get(p.get("baseline_run") or ""), rows.get(p.get("canary_run") or "")
        if not b or not k or b["status"] not in FINISHED or k["status"] not in FINISHED:
            continue
        out.pairs += 1
        bf, kf = b["status"] != "success", k["status"] != "success"
        out.baseline_failures += int(bf)
        out.canary_failures += int(kf)
        out.worse += int(kf and not bf)
        out.better += int(bf and not kf)
        bc.append(float(b["cost_usd"] or 0))
        cc.append(float(k["cost_usd"] or 0))
        cost_diffs.append(cc[-1] - bc[-1])
        bl.append(float(b["latency_ms"] or 0))
        cl.append(float(k["latency_ms"] or 0))
    out.p_failure = stats.mcnemar_greater(out.worse, out.better)
    out.baseline_cost, out.canary_cost = stats.mean(bc), stats.mean(cc)
    out.baseline_latency, out.canary_latency = stats.mean(bl), stats.mean(cl)
    out.p_cost = stats.paired_greater(cost_diffs)
    return out


# ---------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------
@dataclass
class Evaluation:
    release: dict
    policy: dict
    percent: int
    step_started: datetime | None
    canary: ArmStats
    baseline: ArmStats
    canary_step_runs: int
    shadow: ShadowStats | None
    failure_test: tuple[str, float]
    rollback_reasons: list[str] = field(default_factory=list)
    worse_notes: list[str] = field(default_factory=list)
    ready_note: str = ""
    action: str = "wait"            # abort | rollback | step_up | promote | wait
    next_percent: int | None = None
    reason: str = ""
    evaluated_at: str = ""

    @property
    def release_id(self) -> str:
        return self.release["id"]

    def next_action(self) -> str:
        if self.action == "step_up":
            return f"step up to {self.next_percent}%"
        if self.action == "promote":
            return "promote"
        if self.action == "rollback":
            return "ROLL BACK"
        if self.action == "abort":
            return "abort"
        return "wait: " + self.reason

    def to_dict(self) -> dict[str, Any]:
        return {"at": self.evaluated_at, "percent": self.percent, "action": self.action,
                "next_percent": self.next_percent, "reason": self.reason,
                "canary": self.canary.to_dict(), "baseline": self.baseline.to_dict(),
                "canary_runs_this_step": self.canary_step_runs,
                "failure_test": {"test": self.failure_test[0], "p": round(self.failure_test[1], 5)},
                "shadow": self.shadow.to_dict() if self.shadow else None,
                "rollback_reasons": self.rollback_reasons, "not_worse_notes": self.worse_notes,
                "backend": settings().backend}

    def compact(self) -> dict[str, Any]:
        """The few numbers kept in step_history."""
        d = {"canary": [self.canary.failures, self.canary.n], "baseline": [self.baseline.failures, self.baseline.n],
             "p_failure": round(self.failure_test[1], 5), "cost": [self.canary.mean_cost, self.baseline.mean_cost]}
        if self.shadow and self.shadow.pairs:
            d["shadow"] = {"pairs": self.shadow.pairs, "only_canary_failed": self.shadow.worse,
                           "only_baseline_failed": self.shadow.better, "p": round(self.shadow.p_failure, 5)}
        return d


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _p(p: float) -> str:
    return f"p={p:.3f}" if p >= 0.001 else f"p={p:.1e}"


def _delta(rel: dict) -> dict[str, str | None]:
    """What the candidate changes relative to its baseline ({path: new text or None if removed})."""
    base = versioning.load_files(rel["baseline_version"])
    cand = versioning.load_files(rel["candidate_version"])
    out: dict[str, str | None] = {p: t for p, t in cand.items() if base.get(p) != t}
    out.update({p: None for p in base if p not in cand})
    return out


def _conflicts(rel: dict) -> list[str]:
    """Paths where the agent's live config moved away from the release's baseline AND that the
    release cares about: the files the candidate changes and the agent's own prompts. A change
    elsewhere (another agent's prompt promoted meanwhile) does not void this release: during a
    release every run is pinned to the baseline or the candidate, and promotion rebases."""
    live = versioning.active_version(rel["agent"])
    if live in (rel["baseline_version"], rel["candidate_version"]):
        return []
    base, cur = versioning.load_files(rel["baseline_version"]), versioning.load_files(live)
    watched = set(_delta(rel)) | {p for p in set(base) | set(cur) if p.startswith(f"prompts/{rel['agent']}/")}
    return sorted(p for p in watched if base.get(p) != cur.get(p))


def _promotion_version(rel: dict) -> tuple[str, str | None]:
    """The version to make live: the candidate itself, or, when the live config moved on in
    unrelated files meanwhile, the candidate's change applied on top of the live config."""
    live = versioning.active_version(rel["agent"])
    if live in (rel["baseline_version"], rel["candidate_version"]):
        return rel["candidate_version"], None
    files = versioning.apply_changes(versioning.load_files(live), _delta(rel))
    vid = versioning.register(files, parent=live, note=f"release {rel['id'][:8]} rebased onto {live}")
    return vid, f"rebased onto the current live config {live} as {vid}"


def _step_start(rel: dict) -> datetime | None:
    pct = int(rel["canary_percent"] or 0)
    for h in reversed(rel.get("step_history") or []):
        if int(h.get("percent", -1)) == pct and h.get("at"):
            try:
                return as_utc(datetime.fromisoformat(h["at"]))
            except ValueError:
                break
    return as_utc(rel.get("updated_at")) or as_utc(rel.get("created_at"))


def _shadow_record(rel: dict) -> dict:
    snap = rel.get("metrics_snapshot") or {}
    return snap.get("shadow_replay") or {}


def evaluate(rel: dict, pol: dict | None = None) -> Evaluation:
    """Read the evidence for one release and decide what to do (no side effects)."""
    pol = pol or policy()
    agent = rel["agent"]
    started = as_utc(rel["created_at"])
    step_started = _step_start(rel)
    sources = list(pol["live_sources"])
    canary = arm_stats(agent, rel["candidate_version"], [ARM_CANARY], started, sources)
    baseline = arm_stats(agent, rel["baseline_version"], [ARM_BASELINE], started, sources)
    canary_step = arm_stats(agent, rel["candidate_version"], [ARM_CANARY], step_started, sources)
    pairs = _shadow_record(rel).get("pairs") or []
    shadow = shadow_stats(pairs) if pairs else None
    ftest = stats.failure_rate_test(canary.failures, canary.n, baseline.failures, baseline.n)
    pct = int(rel["canary_percent"] or 0)
    ev = Evaluation(release=rel, policy=pol, percent=pct, step_started=step_started, canary=canary,
                    baseline=baseline, canary_step_runs=canary_step.n, shadow=shadow, failure_test=ftest,
                    evaluated_at=db.now().isoformat())
    alpha = float(pol["alpha"])

    # -- abort: someone changed what this release changes ---------------------------------
    conflicts = _conflicts(rel)
    if conflicts:
        ev.action = "abort"
        ev.reason = (f"the live config of {agent} changed during the release in {', '.join(conflicts[:4])} "
                     f"(baseline was {rel['baseline_version']}); promoting would overwrite that change")
        return ev

    # -- rollback triggers --------------------------------------------------------------
    min_n = int(pol["min_runs_rollback"])
    eff = float(pol["min_failure_effect"])
    if canary.n >= min_n and baseline.n >= min_n:
        diff = canary.fail_rate - baseline.fail_rate
        if ftest[1] < alpha and diff >= eff:
            ev.rollback_reasons.append(
                f"canary failure rate {_pct(canary.fail_rate)} vs baseline {_pct(baseline.fail_rate)} "
                f"({ftest[0]} {_p(ftest[1])}, n={canary.n} vs {baseline.n}) at {pct}%")
        if baseline.mean_cost > 0:
            ratio = canary.mean_cost / baseline.mean_cost - 1
            p_cost = stats.welch_greater(canary.costs, baseline.costs)
            if ratio > float(pol["max_cost_increase"]) and p_cost < alpha:
                ev.rollback_reasons.append(
                    f"canary cost per task ${canary.mean_cost:.5f} vs baseline ${baseline.mean_cost:.5f} "
                    f"(+{ratio * 100:.0f}% > +{float(pol['max_cost_increase']) * 100:.0f}%, Welch {_p(p_cost)}) "
                    f"at {pct}%")
        lat_max = pol.get("max_latency_increase")
        if lat_max is not None and baseline.mean_latency > 0:
            ratio = canary.mean_latency / baseline.mean_latency - 1
            p_lat = stats.welch_greater(canary.latencies, baseline.latencies)
            if ratio > float(lat_max) and p_lat < alpha:
                ev.rollback_reasons.append(
                    f"canary latency {canary.mean_latency:.0f} ms vs baseline {baseline.mean_latency:.0f} ms "
                    f"(+{ratio * 100:.0f}%, Welch {_p(p_lat)}) at {pct}%")
    mj = int(pol["min_judge_runs"])
    if len(canary.judge) >= mj and len(baseline.judge) >= mj:
        drop = (baseline.mean_judge or 0) - (canary.mean_judge or 0)
        p_j = stats.welch_greater([-x for x in canary.judge], [-x for x in baseline.judge])
        if drop >= float(pol["max_judge_drop"]) and p_j < alpha:
            ev.rollback_reasons.append(
                f"canary judge score {canary.mean_judge:.2f} vs baseline {baseline.mean_judge:.2f} "
                f"(-{drop:.2f}, Welch {_p(p_j)}) at {pct}%")
    if shadow and shadow.pairs >= int(pol["min_shadow_pairs_rollback"]):
        diff = (shadow.worse - shadow.better) / shadow.pairs
        if shadow.p_failure < alpha and diff >= eff:
            ev.rollback_reasons.append(
                f"shadow replay: canary failed {shadow.canary_failures}/{shadow.pairs} tasks vs baseline "
                f"{shadow.baseline_failures}/{shadow.pairs} ({shadow.worse} tasks fail only on the canary, "
                f"{shadow.better} only on the baseline; McNemar {_p(shadow.p_failure)}) at {pct}%")
        if shadow.cost_ratio is not None:
            ratio = shadow.cost_ratio - 1
            if ratio > float(pol["max_cost_increase"]) and shadow.p_cost < alpha:
                ev.rollback_reasons.append(
                    f"shadow replay: canary cost per task ${shadow.canary_cost:.5f} vs baseline "
                    f"${shadow.baseline_cost:.5f} (+{ratio * 100:.0f}%, paired t {_p(shadow.p_cost)}) at {pct}%")
    if ev.rollback_reasons:
        ev.action = "rollback"
        ev.reason = "; ".join(ev.rollback_reasons)
        return ev

    # -- not worse? ---------------------------------------------------------------------
    margin = float(pol["not_worse_margin"])
    comparable = False
    if canary.n >= 1 and baseline.n >= 5:
        comparable = True
        if canary.fail_rate - baseline.fail_rate > margin:
            ev.worse_notes.append(f"live canary failure rate {_pct(canary.fail_rate)} > baseline "
                                  f"{_pct(baseline.fail_rate)} + {_pct(margin)}")
        if baseline.mean_cost > 0 and canary.mean_cost / baseline.mean_cost - 1 > float(pol["max_cost_increase"]):
            ev.worse_notes.append(f"live canary cost +{(canary.mean_cost / baseline.mean_cost - 1) * 100:.0f}%")
        if canary.mean_judge is not None and baseline.mean_judge is not None and \
                baseline.mean_judge - canary.mean_judge >= float(pol["max_judge_drop"]):
            ev.worse_notes.append(f"live judge score {canary.mean_judge:.2f} vs {baseline.mean_judge:.2f}")
    if shadow and shadow.pairs:
        comparable = True
        if shadow.canary_rate - shadow.baseline_rate > margin:
            ev.worse_notes.append(f"shadow canary failure rate {_pct(shadow.canary_rate)} > baseline "
                                  f"{_pct(shadow.baseline_rate)} + {_pct(margin)}")
        if shadow.cost_ratio is not None and shadow.cost_ratio - 1 > float(pol["max_cost_increase"]):
            ev.worse_notes.append(f"shadow canary cost +{(shadow.cost_ratio - 1) * 100:.0f}%")
    if not comparable:
        ev.worse_notes.append("no baseline to compare with yet (need >= 5 baseline runs or a shadow replay)")

    # -- enough data at this step? --------------------------------------------------------
    need = int(pol["min_runs_per_step"])
    shadow_ok = bool(shadow and shadow.pairs >= int(pol["shadow_min_pairs"]))
    if shadow_ok:
        need = min(need, int(pol["min_live_runs_with_shadow"]))
    ready = ev.canary_step_runs >= need
    ev.ready_note = (f"{ev.canary_step_runs}/{need} canary runs at {pct}%"
                     + (f" (reduced with {shadow.pairs} shadow pairs)" if shadow_ok and shadow else ""))
    if not ready:
        ev.action, ev.reason = "wait", ev.ready_note
        return ev
    if ev.worse_notes:
        ev.action, ev.reason = "wait", "not shown to be no worse: " + "; ".join(ev.worse_notes)
        return ev
    later = [s for s in pol["steps"] if s > pct]
    if not later or pct >= 100:
        ev.action = "promote"
        ev.reason = (f"passed the last step ({pct}%): canary failure rate {_pct(canary.fail_rate)} "
                     f"(n={canary.n}) vs baseline {_pct(baseline.fail_rate)} (n={baseline.n})"
                     + (f"; shadow {shadow.canary_failures}/{shadow.pairs} vs {shadow.baseline_failures}/{shadow.pairs}"
                        if shadow and shadow.pairs else "")
                     + f"; cost ${canary.mean_cost:.5f} vs ${baseline.mean_cost:.5f}")
    else:
        ev.action, ev.next_percent = "step_up", later[0]
        ev.reason = (f"{ev.ready_note}; canary not worse (failure {_pct(canary.fail_rate)} vs "
                     f"{_pct(baseline.fail_rate)}, cost ${canary.mean_cost:.5f} vs ${baseline.mean_cost:.5f})")
    return ev


# ---------------------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------------------
def get_release(release_id: str) -> dict:
    with db.engine().connect() as c:
        rows = c.execute(select(REL).where(REL.c.id.like(release_id + "%"))).mappings().all()
    if not rows:
        raise ReleaseError(f"unknown release {release_id}")
    if len(rows) > 1:
        raise ReleaseError(f"release id prefix {release_id} is ambiguous ({len(rows)} matches)")
    return dict(rows[0])


def list_releases(status: str | None = "active", agent: str | None = None, limit: int = 50) -> list[dict]:
    q = select(REL).order_by(REL.c.created_at.desc()).limit(limit)
    if status:
        q = q.where(REL.c.status == status)
    if agent:
        q = q.where(REL.c.agent == agent)
    with db.engine().connect() as c:
        return [dict(r) for r in c.execute(q).mappings()]


def _merge_snapshot(c, rid: str, snapshot: dict) -> dict:
    """Keep the stored shadow replay record when writing a new evaluation snapshot."""
    cur = c.execute(select(REL.c.metrics_snapshot).where(REL.c.id == rid)).scalar()
    out = dict(snapshot)
    if isinstance(cur, dict) and cur.get("shadow_replay") is not None:
        out["shadow_replay"] = cur["shadow_replay"]
    return out


def _finish_proposal(c, proposal_id: str | None, proposal_status: str, incident_status: str) -> None:
    if not proposal_id:
        return
    P = schema.fix_proposals
    row = c.execute(select(P.c.incident_id).where(P.c.id == proposal_id)).first()
    c.execute(P.update().where(P.c.id == proposal_id).values(status=proposal_status))
    if row and row[0]:
        c.execute(schema.incidents.update().where(schema.incidents.c.id == row[0]).values(status=incident_status))


def _transition(ev: Evaluation, status: str, percent: int, note: str, by: str, outcome: str | None) -> bool:
    """Apply one state change atomically, only if nobody else changed the release meanwhile."""
    rel = ev.release
    now = db.now()
    entry = {"percent": percent, "at": now.isoformat(), "by": by, "note": note, "metrics": ev.compact()}
    with db.engine().begin() as c:
        hist = list(c.execute(select(REL.c.step_history).where(REL.c.id == rel["id"])).scalar() or [])
        values: dict[str, Any] = {"canary_percent": percent, "status": status, "updated_at": now,
                                  "step_history": hist + [entry],
                                  "metrics_snapshot": _merge_snapshot(c, rel["id"], ev.to_dict())}
        if outcome is not None:
            values["outcome_reason"] = outcome
        n = c.execute(REL.update().where(REL.c.id == rel["id"], REL.c.status == "active",
                                         REL.c.canary_percent == ev.percent).values(**values)).rowcount
        if not n:
            return False
        if status == "promoted":
            _finish_proposal(c, rel.get("proposal_id"), "released", "fixed")
        elif status == "rolled_back":
            _finish_proposal(c, rel.get("proposal_id"), "rolled_back", "open")
    return True


def _save_snapshot(ev: Evaluation) -> None:
    with db.engine().begin() as c:
        c.execute(REL.update().where(REL.c.id == ev.release_id, REL.c.status == "active").values(
            metrics_snapshot=_merge_snapshot(c, ev.release_id, ev.to_dict())))


@dataclass
class TickResult:
    release_id: str
    agent: str
    action: str
    percent_before: int
    percent_after: int
    status: str
    reason: str
    applied: bool
    shadow_note: str | None = None
    evaluation: Evaluation | None = None

    def text(self) -> str:
        sim = "  [sim model]" if settings().backend == "sim" else ""
        head = f"release {self.release_id[:8]} ({self.agent}) at {self.percent_before}%: "
        if self.action == "step_up":
            body = f"stepped up to {self.percent_after}% -- {self.reason}"
        elif self.action == "promote":
            body = f"PROMOTED (candidate is now live) -- {self.reason}"
        elif self.action == "rollback":
            body = f"ROLLED BACK automatically -- {self.reason}"
        elif self.action == "abort":
            body = f"aborted -- {self.reason}"
        else:
            body = f"waiting -- {self.reason}"
        if not self.applied and self.action != "wait":
            body += " (not applied: the release changed meanwhile)"
        pre = f"  shadow replay: {self.shadow_note}\n" if self.shadow_note else ""
        return pre + head + body + sim


def apply(ev: Evaluation, by: str = SYSTEM_ACTOR) -> TickResult:
    """Carry out an evaluation's decision."""
    rel = ev.release
    res = TickResult(rel["id"], rel["agent"], ev.action, ev.percent, ev.percent, "active", ev.reason, True,
                     evaluation=ev)
    if ev.action == "step_up":
        res.applied = _transition(ev, "active", int(ev.next_percent or ev.percent), "stepped up: " + ev.reason,
                                  by, None)
        res.percent_after = int(ev.next_percent or ev.percent) if res.applied else ev.percent
    elif ev.action == "promote":
        # Make the candidate live first; if that fails the release stays active and retries next tick.
        vid, rebased = _promotion_version(rel)
        versioning.set_active(rel["agent"], vid)
        if rebased:
            ev.reason += f" ({rebased})"
        res.applied = _transition(ev, "promoted", 100, "promoted: " + ev.reason, by, "promoted: " + ev.reason)
        res.status, res.percent_after = ("promoted", 100) if res.applied else ("active", ev.percent)
    elif ev.action == "rollback":
        res.applied = _transition(ev, "rolled_back", 0, "automatic rollback: " + ev.reason, by,
                                  "automatic rollback: " + ev.reason)
        res.status, res.percent_after = ("rolled_back", 0) if res.applied else ("active", ev.percent)
    elif ev.action == "abort":
        res.applied = _transition(ev, "aborted", 0, "aborted: " + ev.reason, by, "aborted: " + ev.reason)
        res.status, res.percent_after = ("aborted", 0) if res.applied else ("active", ev.percent)
    else:
        _save_snapshot(ev)
    return res


def _maybe_shadow(rel: dict, pol: dict, concurrency: int) -> str | None:
    """Run the shadow replay once per release (retried once per step while it found no tasks)."""
    n = int(pol.get("shadow_tasks") or 0)
    if n <= 0:
        return None
    rec = _shadow_record(rel)
    if rec.get("pairs") or (rec and int(rec.get("percent", -1)) == int(rel["canary_percent"] or 0)):
        return None
    from agentsdoc.release import shadow
    res = shadow.replay_release(rel["id"], n=n, concurrency=concurrency)
    return res.text()


def tick(release_id: str | None = None, *, run_shadow: bool = True, concurrency: int = 4,
         by: str = SYSTEM_ACTOR) -> list[TickResult]:
    """Evaluate and act on one release (id or prefix) or on every active release."""
    rels = [get_release(release_id)] if release_id else list_releases("active")
    pol = policy()
    out: list[TickResult] = []
    for rel in rels:
        if rel["status"] != "active":
            out.append(TickResult(rel["id"], rel["agent"], "none", int(rel["canary_percent"] or 0),
                                  int(rel["canary_percent"] or 0), rel["status"],
                                  f"release is {rel['status']}", False))
            continue
        note = _maybe_shadow(rel, pol, concurrency) if run_shadow else None
        if note:
            rel = get_release(rel["id"])
        res = apply(evaluate(rel, pol), by=by)
        res.shadow_note = note
        out.append(res)
    return out


def run_loop(interval_s: float = 60, max_ticks: int | None = None, report: Callable[[TickResult], None] | None = None,
             sleep: Callable[[float], None] = time.sleep, **kw) -> int:
    """Tick every interval_s seconds until max_ticks (or forever). Returns the ticks done."""
    i = 0
    while True:
        for r in tick(**kw):
            if report:
                report(r)
        i += 1
        if max_ticks is not None and i >= max_ticks:
            return i
        sleep(interval_s)


def rollback(release_id: str, reason: str, decided_by: str | None = None) -> TickResult:
    """Manual rollback (anyone may roll back; the identity is recorded)."""
    from agentsdoc.approvals import human_identity
    if not reason or not reason.strip():
        raise ReleaseError("a rollback needs a reason")
    rel = get_release(release_id)
    if rel["status"] != "active":
        raise ReleaseError(f"release {rel['id'][:8]} is {rel['status']}, not active")
    who = (decided_by or human_identity() or "unknown").strip()
    ev = evaluate(rel)
    ev.action, ev.reason = "rollback", f"manual rollback by {who}: {reason.strip()}"
    res = TickResult(rel["id"], rel["agent"], "rollback", ev.percent, 0, "rolled_back", ev.reason, True,
                     evaluation=ev)
    res.applied = _transition(ev, "rolled_back", 0, ev.reason, who, ev.reason)
    if not res.applied:
        raise ReleaseError(f"release {rel['id'][:8]} changed meanwhile; look at `agentsdoc release status`")
    return res


# ---------------------------------------------------------------------------------------
# Manual start (demos and humans)
# ---------------------------------------------------------------------------------------
def _find_proposal(ref: str) -> dict | None:
    P = schema.fix_proposals
    with db.engine().connect() as c:
        rows = c.execute(select(P).where(P.c.id.like(ref + "%"))).mappings().all()
    if len(rows) > 1:
        raise ReleaseError(f"proposal id prefix {ref} is ambiguous")
    return dict(rows[0]) if rows else None


def _find_version(ref: str) -> str | None:
    t = schema.config_versions
    with db.engine().connect() as c:
        rows = c.execute(select(t.c.id).where(t.c.id.like(ref + "%"))).all()
    if len(rows) > 1:
        raise ReleaseError(f"version prefix {ref} is ambiguous")
    return rows[0][0] if rows else None


def register_config_dir(path: str) -> str:
    """Register a directory laid out like config/ as a config version (candidate for a release)."""
    from pathlib import Path
    p = Path(path)
    if not p.is_dir():
        raise ReleaseError(f"{path} is not a directory")
    files = versioning.snapshot_dir(p)
    if not files:
        raise ReleaseError(f"{path} holds no config files")
    return versioning.register(files, note=f"manual release candidate from {p.name}")


def start(target: str | None, agent: str | None, *, from_config: str | None = None, percent: int | None = None,
          started_by: str | None = None) -> str:
    """Start a release by hand. A proposal goes through approvals (it must be approved by a
    human or by the auto-release policy, and approvals.start_release creates the release).
    A bare config version is a human's own change: the person is recorded as its starter."""
    from agentsdoc import approvals
    if target and not from_config:
        prop = _find_proposal(target)
        if prop is not None:
            if prop["status"] == "gate_passed":
                raise ReleaseError(f"proposal {prop['id'][:8]} passed the gate but is not approved; run "
                                   f"`agentsdoc approve {prop['id'][:8]} --reason ...` (that starts the canary)")
            if prop["status"] != "approved":
                raise ReleaseError(f"proposal {prop['id'][:8]} is {prop['status']}; only approved proposals "
                                   "can be released")
            who = approvals._check_human(started_by)
            try:
                return approvals.start_release(prop["id"], started_by=who, canary_percent=percent)
            except approvals.ApprovalError as e:
                raise ReleaseError(str(e)) from None
    if not agent:
        raise ReleaseError("give --agent for a version release")
    who = approvals._check_human(started_by)
    if from_config:
        candidate = register_config_dir(from_config)
    else:
        candidate = _find_version(target or "")
        if candidate is None:
            raise ReleaseError(f"{target!r} is neither a proposal nor a config version")
    live = versioning.active_version(agent)
    if candidate == live:
        raise ReleaseError(f"{candidate} is already the live version of {agent}")
    if list_releases("active", agent):
        raise ReleaseError(f"{agent} already has an active release; finish it first")
    pct = int(percent if percent is not None else policy()["steps"][0])
    rid, now = db.new_id(), db.now()
    with db.engine().begin() as c:
        c.execute(REL.insert().values(
            id=rid, agent=agent, proposal_id=None, baseline_version=live, candidate_version=candidate,
            canary_percent=pct, status="active",
            step_history=[{"percent": pct, "at": now.isoformat(), "by": who, "note": "canary started by hand"}],
            metrics_snapshot=None, outcome_reason=None, created_at=now, updated_at=now))
    return rid


__all__ = ["DEFAULT_POLICY", "Evaluation", "ReleaseError", "TickResult", "apply", "evaluate", "get_release",
           "list_releases", "policy", "rollback", "run_loop", "set_policy", "start", "tick"]
